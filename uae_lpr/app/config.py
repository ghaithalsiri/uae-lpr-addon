"""Add-on options (``/data/options.json``) and MQTT broker discovery."""

from __future__ import annotations

import json
import logging
import os
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

DEFAULTS: dict = {
    "frigate_url": "http://ccab4aaf-frigate:5000",
    "frigate_topic_prefix": "frigate",
    "cameras": [],
    "labels": ["car", "motorcycle", "bus", "license_plate"],
    "image_source": "latest",
    "max_frames_per_event": 8,
    "min_frame_interval": 0.7,
    "follow_car_seconds": 10,
    "clear_read_confidence": 0.7,
    "use_frigate_lpr_text": True,
    "set_frigate_sub_label": True,
    "min_confidence": 0.55,
    "publish_unknown_plates": True,
    "known_plate_max_distance": 1.0,
    "default_emirate": "",
    "auto_learn": True,
    "ocr_model": "cct-s-v2-global-model",
    "detector_model": "yolo-v9-t-384-license-plate-end2end",
    "detector_threshold": 0.35,
    "inference_device": "auto",
    "custom_model": False,
    "vehicle_model": True,
    "notify_entity": "",
    "notify_for": "others",
    "notify_cooldown": 10,
    "waha_url": "",
    "waha_api_key": "",
    "waha_session": "default",
    "waha_chat_ids": [],
    "known_plates": [],
    "watchdog": True,
    "watchdog_quiet_hours": 24,
    "keep_days": 30,
    "picture_days": 0,
    "mqtt_host": "",
    "mqtt_port": 1883,
    "mqtt_username": "",
    "mqtt_password": "",
    "mqtt_topic_prefix": "uae_lpr",
    "log_level": "info",
}


@dataclass
class Settings:
    raw: dict = field(default_factory=dict)
    data_dir: Path = Path("/data")
    share_dir: Path = Path("/share/uae_lpr")
    web_port: int = 8099

    def __getattr__(self, item):
        try:
            return self.raw[item]
        except KeyError as exc:
            raise AttributeError(item) from exc

    @property
    def custom_model_dir(self) -> Path:
        """A model you copied by hand (the custom_model option); /share is read-only here."""
        return self.share_dir / "models"

    @property
    def trained_model_dir(self) -> Path:
        """The model switched on in the Training tab (kept with the add-on's data)."""
        return self.data_dir / "models"


def load_settings() -> Settings:
    path = Path(os.environ.get("OPTIONS_FILE", "/data/options.json"))
    raw = dict(DEFAULTS)
    if path.exists():
        raw.update(json.loads(path.read_text()))
    else:
        log.warning("%s not found, using defaults", path)
    # Environment overrides for running outside the Supervisor (docker compose).
    for key, default in DEFAULTS.items():
        env = os.environ.get(f"UAE_LPR_{key.upper()}")
        if env is None:
            continue
        if isinstance(default, bool):
            raw[key] = env.lower() in ("1", "true", "yes", "on")
        elif isinstance(default, int):
            raw[key] = int(env)
        elif isinstance(default, float):
            raw[key] = float(env)
        elif isinstance(default, list):
            raw[key] = json.loads(env) if env.startswith("[") else [s.strip() for s in env.split(",") if s.strip()]
        else:
            raw[key] = env
    raw["frigate_url"] = raw["frigate_url"].rstrip("/")
    if not raw["frigate_url"].startswith(("http://", "https://")):
        raise ValueError("frigate_url must start with http:// or https://")
    return Settings(
        raw=raw,
        data_dir=Path(os.environ.get("DATA_DIR", "/data")),
        share_dir=Path(os.environ.get("SHARE_DIR", "/share/uae_lpr")),
        web_port=int(os.environ.get("WEB_PORT", "8099")),
    )


def resolve_mqtt(settings: Settings) -> dict:
    """Explicit options win; otherwise ask the Supervisor for the MQTT add-on."""
    if settings.mqtt_host:
        return {
            "host": settings.mqtt_host,
            "port": int(settings.mqtt_port),
            "username": settings.mqtt_username or None,
            "password": settings.mqtt_password or None,
        }
    token = os.environ.get("SUPERVISOR_TOKEN")
    if token:
        req = urllib.request.Request(
            "http://supervisor/services/mqtt",
            headers={"Authorization": f"Bearer {token}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.load(resp)["data"]
            return {
                "host": data["host"],
                "port": int(data.get("port", 1883)),
                "username": data.get("username"),
                "password": data.get("password"),
            }
        except Exception as exc:  # noqa: BLE001
            log.error("Could not get MQTT details from the Supervisor: %s", exc)
    return {"host": "core-mosquitto", "port": 1883, "username": None, "password": None}
