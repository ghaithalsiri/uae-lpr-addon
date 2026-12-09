"""MQTT bridge: Frigate events in, Home Assistant entities/events out."""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import cv2
import numpy as np
import paho.mqtt.client as mqtt

from .processor import Processor
from .uae_plates import normalize

log = logging.getLogger(__name__)
DEVICE = {
    "identifiers": ["uae_lpr"],
    "name": "UAE Plate Recognition",
    "manufacturer": "UAE LPR add-on",
    "model": "Frigate UAE LPR",
}


def _q(part: str) -> str:
    """URL-escape a path segment that came from MQTT (event id, camera name)."""
    return urllib.parse.quote(str(part), safe="")


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in text.lower()).strip("_")


class FrigateClient:
    def __init__(self, base_url: str) -> None:
        self.base = base_url

    def _get(self, path: str, timeout: float = 8.0) -> bytes:
        with urllib.request.urlopen(self.base + path, timeout=timeout) as resp:
            return resp.read()

    def image(self, camera: str, event_id: str, source: str) -> np.ndarray | None:
        paths = []
        if source == "snapshot":
            paths.append(f"/api/events/{_q(event_id)}/snapshot.jpg?bbox=0&crop=0&timestamp=0&quality=100")
        paths.append(f"/api/{_q(camera)}/latest.jpg?quality=100")
        for path in paths:
            try:
                data = self._get(path)
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    return img
            except (urllib.error.URLError, TimeoutError, OSError, cv2.error) as exc:
                log.debug("Frigate fetch %s failed: %s", path, exc)
        return None

    def cameras(self) -> list[str]:
        """Camera names from Frigate's config (raises if Frigate is unreachable)."""
        return sorted(json.loads(self._get("/api/config")).get("cameras", {}))

    def _post(self, path: str, body: dict) -> None:
        req = urllib.request.Request(
            f"{self.base}{path}", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            urllib.request.urlopen(req, timeout=5).read()
        except Exception as exc:  # noqa: BLE001
            log.debug("Frigate POST %s failed: %s", path, exc)

    @staticmethod
    def _score(score: float) -> float:
        return round(min(max(score, 0.01), 1.0), 2)  # Frigate requires 0 < score <= 1

    def set_sub_label(self, event_id: str, label: str, score: float) -> None:
        self._post(f"/api/events/{_q(event_id)}/sub_label",
                   {"subLabel": label[:100], "subLabelScore": self._score(score)})

    def set_recognized_plate(self, event_id: str, plate: str, score: float) -> None:
        """Frigate 0.16+: store the plate on the event (searchable in Frigate's UI)."""
        self._post(f"/api/events/{_q(event_id)}/recognized_license_plate",
                   {"recognizedLicensePlate": plate[:100],
                    "recognizedLicensePlateScore": self._score(score)})


def camera_names(cameras) -> set[str]:
    """Frigate camera names; Home Assistant entity IDs ("camera.driveway") are accepted."""
    names = set()
    for c in cameras or []:
        if c is None:
            continue
        c = str(c).strip().removeprefix("camera.")
        if c:
            names.add(c)
    return names


class Bridge:
    def __init__(self, settings, processor: Processor, mqtt_conf: dict) -> None:
        self.s = settings
        self.p = processor
        self.frigate = FrigateClient(settings.frigate_url)
        self.prefix = settings.mqtt_topic_prefix
        self.fprefix = settings.frigate_topic_prefix
        self.cameras = camera_names(settings.cameras)
        self._camera_keys = {c.lower() for c in self.cameras}  # Frigate names are case-sensitive
        self.labels = set(settings.labels or [])
        self.jobs: queue.Queue = queue.Queue(maxsize=32)
        self._announced: set[str] = set()
        # Plates we wrote back to Frigate, per event: Frigate echoes them over MQTT
        # and they must not be counted as new evidence.
        self._written: dict[str, str] = {}
        self.connected = False

        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="uae_lpr_addon")
        if mqtt_conf.get("username"):
            self.client.username_pw_set(mqtt_conf["username"], mqtt_conf.get("password"))
        self.client.will_set(f"{self.prefix}/status", "offline", retain=True)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message
        self.mqtt_conf = mqtt_conf
        processor.publishers.append(self.publish_result)

    # ------------------------------------------------------------ lifecycle
    def start(self) -> None:
        self.client.reconnect_delay_set(1, 30)
        self.client.connect_async(self.mqtt_conf["host"], int(self.mqtt_conf["port"]), keepalive=30)
        self.client.loop_start()
        threading.Thread(target=self._worker, name="lpr-worker", daemon=True).start()
        threading.Thread(target=self._sweeper, name="lpr-sweeper", daemon=True).start()
        threading.Thread(target=self._check_frigate, name="frigate-check", daemon=True).start()

    def _check_frigate(self) -> None:
        """Log once whether Frigate is reachable and the configured cameras exist."""
        url, warned = self.s.frigate_url, False
        while True:
            try:
                names = self.frigate.cameras()
                break
            except Exception as exc:  # noqa: BLE001
                if not warned:
                    log.warning("Cannot reach Frigate at %s (%s). Check frigate_url; "
                                "retrying every 60 s", url, exc)
                    warned = True
                time.sleep(60)
        log.info("Frigate reachable at %s. Frigate cameras: %s", url, ", ".join(names) or "none")
        by_key = {n.lower(): n for n in names}
        for wanted in sorted(self.cameras) if self.cameras else names:
            cam = by_key.get(wanted.lower())
            if cam is None:
                log.warning("Camera '%s' is not a Frigate camera. Use one of: %s",
                            wanted, ", ".join(names))
                continue
            img = self.frigate.image(cam, "", "latest")
            if img is None:
                log.warning("%s: could not get a picture from Frigate", cam)
            else:
                log.info("%s: OK, receiving pictures (%dx%d)", cam, img.shape[1], img.shape[0])

    def stop(self) -> None:
        try:
            self.client.publish(f"{self.prefix}/status", "offline", retain=True)
            self.client.loop_stop()
            self.client.disconnect()
        except Exception:  # noqa: BLE001
            pass

    def _on_connect(self, client, userdata, flags, reason_code, properties=None):
        if reason_code.is_failure:
            log.error("MQTT connection refused: %s", reason_code)
            return
        self.connected = True
        log.info("Connected to MQTT %s:%s", self.mqtt_conf["host"], self.mqtt_conf["port"])
        client.subscribe(f"{self.fprefix}/events")
        client.subscribe(f"{self.fprefix}/tracked_object_update")
        client.subscribe("homeassistant/status")
        client.publish(f"{self.prefix}/status", "online", retain=True)
        self._announced.clear()
        self._announce_global()
        for cam in self.cameras:
            self._announce_camera(cam)

    def _on_disconnect(self, client, userdata, flags, reason_code, properties=None):
        self.connected = False
        log.warning("MQTT disconnected (%s), reconnecting", reason_code)

    # --------------------------------------------------------------- inbound
    def _on_message(self, client, userdata, msg):
        try:
            if msg.topic == "homeassistant/status":
                if msg.payload == b"online":  # HA restarted: re-announce entities
                    self._announced.clear()
                    self._announce_global()
                    for cam in self.cameras:
                        self._announce_camera(cam)
                return
            payload = json.loads(msg.payload)
            if msg.topic.endswith("/tracked_object_update"):
                self._on_tracked_update(payload)
            else:
                self._on_event(payload)
        except Exception:  # noqa: BLE001
            log.exception("Bad message on %s", msg.topic)

    def _wanted(self, camera) -> bool:
        return not self._camera_keys or str(camera or "").lower() in self._camera_keys

    def _accept(self, after: dict) -> bool:
        if not self._wanted(after.get("camera")):
            return False
        if self.labels and after.get("label") not in self.labels:
            return False
        return not after.get("false_positive", False)

    def _on_event(self, payload: dict) -> None:
        kind = payload.get("type")
        after = payload.get("after") or {}
        if not self._accept(after):
            return
        event_id, camera, label = after["id"], after["camera"], after["label"]
        # Frigate 0.16+ native LPR text: feed it into the vote.
        if self.s.use_frigate_lpr_text:
            text = after.get("recognized_license_plate")
            if text and normalize(text) != self._written.get(event_id):
                score = float(after.get("recognized_license_plate_score") or 0.8)
                self.p.add_frigate_text(event_id, camera, label, text, score)
        if kind == "end":
            self._enqueue(("end", event_id, after.get("end_time")))
            self._written.pop(event_id, None)
            return
        # Parked cars: a few frames are enough.
        if after.get("stationary") and self.p.frames_done(event_id) >= 3:
            return
        if not self.p.wants_frame(event_id):
            return
        roi, roi_is_plate = None, False
        if label == "license_plate":
            roi, roi_is_plate = after.get("box"), True
        else:
            for attr in after.get("current_attributes") or []:
                if attr.get("label") == "license_plate" and attr.get("box"):
                    roi, roi_is_plate = attr["box"], True
                    break
            else:
                roi = after.get("box")
        self._enqueue(("frame", event_id, camera, label, roi, roi_is_plate))

    def _on_tracked_update(self, payload: dict) -> None:
        if payload.get("type") != "lpr" or not self.s.use_frigate_lpr_text:
            return
        camera = payload.get("camera", "")
        if not self._wanted(camera):
            return
        # "plate" is the text read; "name" is the owner name from Frigate's known
        # plates (e.g. "John's Car") and must never be treated as a plate.
        text = payload.get("plate")
        if text and payload.get("id") and normalize(text) != self._written.get(payload["id"]):
            self.p.add_frigate_text(payload["id"], camera, "car", text,
                                    float(payload.get("score") or 0.8))

    def _enqueue(self, job) -> None:
        try:
            self.jobs.put_nowait(job)
        except queue.Full:
            if job[0] == "end":
                self.jobs.put(job)  # never lose an end
            else:
                log.debug("Worker busy, dropping frame for %s", job[1])

    def _worker(self) -> None:
        while True:
            job = self.jobs.get()
            try:
                if job[0] == "end":
                    self.p.end_event(job[1], ended=job[2] if len(job) > 2 else None)
                    continue
                _, event_id, camera, label, roi, roi_is_plate = job
                if not self.p.wants_frame(event_id):
                    continue
                img = self.frigate.image(camera, event_id, self.s.image_source)
                if img is None:
                    log.warning("Could not fetch an image for %s from %s", camera, self.s.frigate_url)
                    continue
                self.p.add_image(event_id, camera, label, img, roi, roi_is_plate)
            except Exception:  # noqa: BLE001
                log.exception("Processing job %s failed", job[:2])

    def _sweeper(self) -> None:
        last_purge = 0.0
        while True:
            time.sleep(15)
            try:
                self.p.sweep()
                if time.time() - last_purge > 6 * 3600:
                    last_purge = time.time()
                    removed = self.p.storage.purge(int(self.s.keep_days))
                    if removed:
                        log.info("Purged %d old unverified reads", removed)
                    days = int(self.s.raw.get("picture_days") or 0)
                    if days:
                        done = self.p.storage.clear_pictures(days)
                        if done["files"]:
                            log.info("Deleted %d pictures older than %d days (%.1f MB)",
                                     done["files"], days, done["bytes"] / 1e6)
            except Exception:  # noqa: BLE001
                log.exception("Sweeper failed")

    # -------------------------------------------------------------- outbound
    def _disc(self, component: str, object_id: str, config: dict) -> None:
        config = {
            "unique_id": f"uae_lpr_{object_id}",
            "object_id": f"uae_lpr_{object_id}",
            "availability_topic": f"{self.prefix}/status",
            "device": DEVICE,
            **config,
        }
        self.client.publish(f"homeassistant/{component}/uae_lpr/{object_id}/config",
                            json.dumps(config), retain=True)

    def _announce_global(self) -> None:
        self._disc("sensor", "last_plate", {
            "name": "Last plate",
            "icon": "mdi:car-search",
            "state_topic": f"{self.prefix}/last/state",
            "value_template": "{{ value_json.display }}",
            "json_attributes_topic": f"{self.prefix}/last/state",
        })
        self._disc("image", "last_plate_image", {
            "name": "Last plate image",
            "image_topic": f"{self.prefix}/last/image",
            "content_type": "image/jpeg",
        })
        self._disc("event", "plate", {
            "name": "Plate detected",
            "icon": "mdi:car-info",
            "state_topic": f"{self.prefix}/event",
            "event_types": ["known_plate", "seen_before", "unknown_plate"],
        })

    def _announce_camera(self, camera: str) -> None:
        if camera in self._announced:
            return
        self._announced.add(camera)
        slug = _slug(camera)
        self._disc("sensor", f"{slug}_plate", {
            "name": f"{camera} plate",
            "icon": "mdi:car-search",
            "state_topic": f"{self.prefix}/{slug}/state",
            "value_template": "{{ value_json.display }}",
            "json_attributes_topic": f"{self.prefix}/{slug}/state",
        })
        self._disc("image", f"{slug}_plate_image", {
            "name": f"{camera} plate image",
            "image_topic": f"{self.prefix}/{slug}/image",
            "content_type": "image/jpeg",
        })

    def publish_result(self, result: dict, crop_jpeg: bytes | None) -> None:
        camera = result["camera"]
        self._announce_camera(camera)
        body = json.dumps(result)
        # Camera names arrive over MQTT: never let one inject MQTT wildcards/levels.
        cam = _slug(camera)
        self.client.publish(f"{self.prefix}/{cam}/state", body, retain=True)
        self.client.publish(f"{self.prefix}/last/state", body, retain=True)
        self.client.publish(f"{self.prefix}/detection", body)
        event_type = ("known_plate" if result["known"]
                      else "seen_before" if result["seen_before"] else "unknown_plate")
        self.client.publish(f"{self.prefix}/event", json.dumps({"event_type": event_type, **result}))
        if crop_jpeg:
            self.client.publish(f"{self.prefix}/{cam}/image", crop_jpeg, retain=True)
            self.client.publish(f"{self.prefix}/last/image", crop_jpeg, retain=True)
        if self.s.set_frigate_sub_label and result.get("event_id"):
            event_id, conf = result["event_id"], result["confidence"]
            label = result["name"] or result["display"]
            plate = f"{result['code']}{result['number']}"
            self._written[event_id] = plate
            if len(self._written) > 500:  # events normally end; bound it anyway
                self._written.pop(next(iter(self._written)))

            def write_back() -> None:
                self.frigate.set_sub_label(event_id, label, conf)
                self.frigate.set_recognized_plate(event_id, plate, conf)

            threading.Thread(target=write_back, daemon=True).start()
