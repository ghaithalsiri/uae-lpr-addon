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

    def image(self, camera: str, event_id: str, source: str = "latest") -> np.ndarray | None:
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


def frigate_plate(after: dict) -> tuple[str, float]:
    """Frigate's own plate read of an event: text and score. Older versions send the text
    and the score in two fields; newer ones (0.17+) a [text, score] list in one."""
    value = after.get("recognized_license_plate")
    score = after.get("recognized_license_plate_score")
    if isinstance(value, (list, tuple)):
        texts = [v for v in value if isinstance(v, str)]
        nums = [v for v in value if isinstance(v, (int, float)) and not isinstance(v, bool)]
        value = texts[0] if texts else ""
        if score is None and nums:
            score = nums[0]
    if not isinstance(value, str):
        return "", 0.0
    try:
        score = float(score) if score is not None else 0.8
    except (TypeError, ValueError):
        score = 0.8
    return value.strip(), score


def widen_box(roi, is_plate: bool):
    """The area to read when Frigate's box is a moment old: the car has moved on."""
    if roi is None:
        return None
    x1, y1, x2, y2 = [float(v) for v in roi]
    w, h = x2 - x1, y2 - y1
    if is_plate:  # a plate box: the car around it, then some room to move
        return (max(0.0, x1 - 3 * w), max(0.0, y1 - 5 * h), x2 + 3 * w, y2 + 3 * h)
    return (max(0.0, x1 - 0.3 * w), max(0.0, y1 - 0.3 * h), x2 + 0.3 * w, y2 + 0.3 * h)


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
        # Cars being read: the latest box Frigate gave, so pictures can be taken between
        # Frigate's updates (it sends few while a car rolls slowly up a driveway).
        self._active: dict[str, dict] = {}
        self._queued: set[str] = set()  # events with a picture job waiting
        self._jobs_lock = threading.Lock()
        self._announced: set[str] = set()
        # Plates we wrote back to Frigate, per event: Frigate echoes them over MQTT
        # and they must not be counted as new evidence.
        self._written: dict[str, str] = {}
        self.connected = False
        self.last_event = 0.0  # when Frigate last sent an event we read (health watchdog)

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
        threading.Thread(target=self._follower, name="lpr-follow", daemon=True).start()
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
        self.last_event = time.time()
        event_id, camera, label = after["id"], after["camera"], after["label"]
        # Frigate 0.16+ native LPR text: feed it into the vote.
        if self.s.use_frigate_lpr_text:
            text, score = frigate_plate(after)
            if text and normalize(text) != self._written.get(event_id):
                try:
                    self.p.add_frigate_text(event_id, camera, label, text, score)
                except Exception:  # noqa: BLE001 - never let it stop the car being read
                    log.exception("Frigate's plate text %r could not be used", text)
        if kind == "end":
            self._enqueue(("end", event_id, after.get("end_time")))
            self._written.pop(event_id, None)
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
        with self._jobs_lock:
            self._active[event_id] = {"camera": camera, "label": label, "roi": roi,
                                      "roi_is_plate": roi_is_plate, "fresh": True,
                                      "stationary": bool(after.get("stationary"))}
        # Parked cars: a few frames are enough.
        if after.get("stationary") and self.p.frames_done(event_id) >= 3:
            return
        if self.p.wants_frame(event_id):
            self._enqueue_frame(event_id)

    def _enqueue_frame(self, event_id: str) -> None:
        """One waiting picture job per car: it reads the latest box when it runs."""
        with self._jobs_lock:
            if event_id in self._queued:
                return
            self._queued.add(event_id)
        if not self._enqueue(("frame", event_id)):
            with self._jobs_lock:
                self._queued.discard(event_id)

    def follow_due(self, now: float | None = None) -> list[str]:
        """Cars to take another picture of now: no plate published yet, still within
        ``follow_car_seconds`` of being seen, not parked, and the frame interval passed."""
        follow = float(self.s.raw.get("follow_car_seconds", 10) or 0)
        if follow <= 0:
            return []
        now = time.time() if now is None else now
        with self._jobs_lock:
            active = [(e, i) for e, i in self._active.items() if e not in self._queued]
        due = []
        for event_id, info in active:
            st = self.p.events.get(event_id)
            if st is None or st.published_key is not None or info["stationary"]:
                continue
            if now - st.started > follow or not self.p.wants_frame(event_id):
                continue
            due.append(event_id)
        return due

    def unsure_after(self) -> float:
        """Seconds to wait before an unsure read is sent while the car is still there."""
        follow = float(self.s.raw.get("follow_car_seconds", 10) or 0)
        return max(follow, 5.0) + 5.0

    def _follower(self) -> None:
        tick = 0
        while True:
            time.sleep(0.2)
            tick += 1
            try:
                for event_id in self.follow_due():
                    self._enqueue_frame(event_id)
                if tick % 5 == 0:  # once a second
                    for event_id in self.p.unsure_due(self.unsure_after()):
                        self._enqueue(("unsure", event_id))
            except Exception:  # noqa: BLE001
                log.exception("Following cars failed")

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

    def _enqueue(self, job) -> bool:
        try:
            self.jobs.put_nowait(job)
        except queue.Full:
            if job[0] == "end":
                self.jobs.put(job)  # never lose an end
            else:
                log.debug("Worker busy, dropping frame for %s", job[1])
                return False
        return True

    def take_job(self, event_id: str):
        """What a picture job for ``event_id`` should read: (camera, label, roi,
        roi_is_plate, source), or None when the car has gone. Frigate's box is used as
        is the first time; after that the car has moved, so a wider area is read."""
        with self._jobs_lock:
            self._queued.discard(event_id)
            info = self._active.get(event_id)
            if info is None:
                return None
            roi, is_plate, fresh = info["roi"], info["roi_is_plate"], info["fresh"]
            info["fresh"] = False
        if fresh:
            return info["camera"], info["label"], roi, is_plate, self.s.image_source
        return info["camera"], info["label"], widen_box(roi, is_plate), False, "latest"

    def car_box(self, event_id: str):
        """Frigate's latest box of the car itself (None when it is a plate box)."""
        with self._jobs_lock:
            info = self._active.get(event_id)
            if info is None or info["roi_is_plate"]:
                return None
            return info["roi"]

    def _worker(self) -> None:
        while True:
            job = self.jobs.get()
            try:
                if job[0] == "end":
                    with self._jobs_lock:
                        self._active.pop(job[1], None)
                        self._queued.discard(job[1])
                    self.p.end_event(job[1], ended=job[2] if len(job) > 2 else None)
                    continue
                if job[0] == "unsure":
                    self.p.notify_unsure(job[1])
                    continue
                event_id = job[1]
                if not self.p.wants_frame(event_id):
                    with self._jobs_lock:
                        self._queued.discard(event_id)
                    continue
                taken = self.take_job(event_id)
                if taken is None:
                    continue
                camera, label, roi, roi_is_plate, source = taken
                img = self.frigate.image(camera, event_id, source)
                if img is None:
                    log.warning("Could not fetch an image for %s from %s", camera, self.s.frigate_url)
                    continue
                self.p.add_image(event_id, camera, label, img, roi, roi_is_plate,
                                 None if roi_is_plate else self.car_box(event_id))
            except Exception:  # noqa: BLE001
                log.exception("Processing job %s failed", job[:2])

    def _sweeper(self) -> None:
        last_purge = 0.0
        while True:
            time.sleep(15)
            try:
                self.p.sweep()
                with self._jobs_lock:  # cars whose end message never came
                    for e in [e for e in self._active if e not in self.p.events and e not in self._queued]:
                        self._active.pop(e, None)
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
