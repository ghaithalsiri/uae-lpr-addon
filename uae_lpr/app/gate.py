"""Open a gate for your cars, through Home Assistant.

A publisher like the notifier: for each published read it opens the gate entity when
the read is one of your trusted plates (``known``) switched on for the gate in My cars,
seen by one of the gate cameras, within the gate hours, and not right after the last
opening. ``strict`` requires the full plate (code and number) to be read.

The gate is set up in the panel (My cars → Gate settings): the entity is chosen from
Home Assistant's own entities, the cameras from the add-on's cameras. The settings are
saved in the add-on's database.

The entity's domain decides the action: cover.open_cover, switch/input_boolean/script
turn_on, light turn_on, button/input_button press, lock.unlock. A switch, light or input
boolean used as a relay can be turned off again after ``pulse`` seconds (a "button press").
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from datetime import datetime

log = logging.getLogger(__name__)

ACTIONS = {
    "cover": ("cover", "open_cover"),
    "switch": ("switch", "turn_on"),
    "light": ("light", "turn_on"),
    "input_boolean": ("input_boolean", "turn_on"),
    "script": ("script", "turn_on"),
    "button": ("button", "press"),
    "input_button": ("input_button", "press"),
    "lock": ("lock", "unlock"),
}
PULSE_DOMAINS = ("switch", "light", "input_boolean")  # can be turned off again
STRICT_MATCHES = ("exact", "alias")  # the whole plate was read (or a misread you taught)


DEFAULTS = {"entity": "", "name": "", "cameras": [], "hours": "", "strict": False, "cooldown": 60,
            "notify": True, "pulse": 0}


def clean_settings(d: dict) -> dict:
    """Validated gate settings from the panel; raises ValueError with a readable reason."""
    out = dict(DEFAULTS)
    entity = str(d.get("entity") or "").strip()
    if entity and entity.split(".", 1)[0] not in ACTIONS:
        raise ValueError(f"{entity} can't be opened: choose a cover, switch, light, button, "
                         "lock, script or input_boolean")
    out["entity"] = entity
    out["name"] = str(d.get("name") or "").strip()[:80] if entity else ""
    out["cameras"] = sorted({str(c).strip().removeprefix("camera.") for c in d.get("cameras") or []
                             if str(c).strip()})
    hours = str(d.get("hours") or "").strip()
    if hours and parse_hours(hours) is None:
        raise ValueError("Hours must look like 05:30-23:00")
    out["hours"] = hours
    out["strict"] = bool(d.get("strict"))
    try:
        out["cooldown"] = min(max(int(d.get("cooldown", 60)), 0), 3600)
    except (TypeError, ValueError):
        raise ValueError("Cooldown must be a number of seconds") from None
    out["notify"] = bool(d.get("notify", True))
    try:
        pulse = float(d.get("pulse") or 0)
    except (TypeError, ValueError):
        raise ValueError("Turn-off time must be a number of seconds") from None
    out["pulse"] = min(max(pulse, 0.0), 60.0) if entity.split(".", 1)[0] in PULSE_DOMAINS else 0
    return out


def settings_from_options(raw: dict) -> dict | None:
    """Gate settings from the 0.5.2 add-on options (gate_entity …), to carry them over
    to the panel once. None when they weren't set."""
    if not str(raw.get("gate_entity") or "").strip():
        return None
    try:
        return clean_settings({"entity": raw.get("gate_entity"), "cameras": raw.get("gate_cameras"),
                               "hours": raw.get("gate_hours"), "strict": raw.get("gate_strict"),
                               "cooldown": raw.get("gate_cooldown", 60),
                               "notify": raw.get("gate_notify", True)})
    except ValueError:
        return None


def parse_hours(text: str) -> tuple[int, int] | None:
    """'05:30-23:00' -> minutes of the day (start, end); may wrap past midnight.
    Empty or invalid: None (any time)."""
    text = (text or "").strip()
    if not text:
        return None
    try:
        a, b = (t.strip() for t in text.split("-"))
        mins = []
        for t in (a, b):
            h, m = (int(x) for x in t.split(":"))
            if not (0 <= h <= 24 and 0 <= m < 60):
                raise ValueError
            mins.append(h * 60 + m)
        return (mins[0], mins[1]) if mins[0] != mins[1] else None
    except ValueError:
        return None


def in_hours(hours: tuple[int, int] | None, when: datetime) -> bool:
    if hours is None:
        return True
    start, end = hours
    now = when.hour * 60 + when.minute
    return start <= now < end if start <= end else (now >= start or now < end)


class GateOpener:
    def __init__(self, entity: str, cameras: list | None = None, hours: str = "",
                 strict: bool = False, cooldown: float = 60, notify: bool = True,
                 api: str | None = None, token: str | None = None, threaded: bool = True) -> None:
        self.configure({"entity": entity, "cameras": cameras or [], "hours": hours,
                        "strict": strict, "cooldown": cooldown, "notify": notify})
        self.api = api or "http://supervisor/core/api"
        self.token = token if token is not None else os.environ.get("SUPERVISOR_TOKEN", "")
        self.threaded = threaded
        self.allowed = lambda: set()   # set by main: your plates switched on for the gate
        self.notifier = None           # set by main: tells you when the gate opened
        self.recent: deque = deque(maxlen=15)
        self.opened = 0
        self.last_error = ""
        self._last_open = 0.0
        self._events: set[str] = set()
        self._lock = threading.Lock()

    def configure(self, d: dict) -> None:
        """Apply settings (from the panel); takes effect for the next car."""
        self.entity = str(d.get("entity") or "").strip()
        self.entity_name = str(d.get("name") or "").strip()
        self.camera_list = [str(c).strip().removeprefix("camera.") for c in d.get("cameras") or []
                            if str(c).strip()]
        self.cameras = {c.lower() for c in self.camera_list}
        self.hours_text = str(d.get("hours") or "").strip()
        self.hours = parse_hours(self.hours_text)
        self.strict = bool(d.get("strict"))
        self.cooldown = float(d.get("cooldown", 60))
        self.notify = bool(d.get("notify", True))
        self.pulse = float(d.get("pulse") or 0) if self.domain in PULSE_DOMAINS else 0.0

    def settings(self) -> dict:
        return {"entity": self.entity, "name": self.entity_name, "cameras": self.camera_list,
                "hours": self.hours_text if self.hours else "", "strict": self.strict,
                "cooldown": int(self.cooldown), "notify": self.notify,
                "pulse": int(self.pulse) if self.pulse == int(self.pulse) else self.pulse}

    def list_entities(self) -> list[dict]:
        """Home Assistant entities a gate can be: covers, switches, buttons, locks, scripts,
        input booleans and input buttons, with their names and states."""
        if not self.token:
            raise RuntimeError("No Home Assistant API access (runs only as a Home Assistant add-on)")
        status, text = self._request("GET", "/states")
        if status != 200:
            raise RuntimeError(f"Home Assistant answered {status}: {text[:200]}")
        states = json.loads(text)
        if not isinstance(states, list):
            raise RuntimeError("Home Assistant sent no entity list")
        out = []
        for st in states:
            if not isinstance(st, dict):
                continue
            eid = st.get("entity_id", "")
            domain = eid.split(".", 1)[0]
            if domain in ACTIONS:
                attrs = st.get("attributes") or {}
                out.append({"entity_id": eid, "domain": domain, "state": st.get("state", ""),
                            "name": attrs.get("friendly_name") or eid,
                            "device_class": attrs.get("device_class") or ""})
        # Gates and garage doors first, then by domain and name.
        gateish = lambda e: e["device_class"] in ("gate", "garage", "door") or any(  # noqa: E731
            w in (e["name"] + e["entity_id"]).lower() for w in ("gate", "garage", "barrier", "door"))
        order = list(ACTIONS)
        return sorted(out, key=lambda e: (not gateish(e), order.index(e["domain"]), e["name"].lower()))

    @property
    def domain(self) -> str:
        return self.entity.split(".", 1)[0] if "." in self.entity else ""

    @property
    def enabled(self) -> bool:
        return self.domain in ACTIONS

    def describe(self) -> dict:
        return {"enabled": self.enabled, **self.settings(), "opened": self.opened,
                "last_error": self.last_error, "recent": list(self.recent),
                "error": "" if self.enabled or not self.entity else
                f"{self.entity}: use a cover, switch, light, button, lock, script or input_boolean"}

    def _note(self, result: dict, status: str, reason: str = "") -> None:
        self.recent.appendleft({"ts": time.time(), "plate": result.get("display", ""),
                                "name": result.get("name") or "", "camera": result.get("camera", ""),
                                "status": status, "reason": reason})
        log.info("Gate %s: %s%s", status, result.get("display", ""), f" ({reason})" if reason else "")

    # ------------------------------------------------------------ deciding
    def decide(self, result: dict, now: float | None = None) -> str | None:
        """None to open, else why not. Reads that aren't yours are ignored silently ('')."""
        key = result.get("known_key")
        if not result.get("known") or not key:
            return ""
        if key not in self.allowed():
            return "this car isn't switched on for the gate (My cars)"
        cam = str(result.get("camera", "")).lower()
        if self.cameras and cam not in self.cameras:
            return f"camera {result.get('camera')} isn't a gate camera"
        if self.strict and result.get("match") not in STRICT_MATCHES:
            return f"only part of the plate was read (match: {result.get('match')}); full plate only is on"
        now = time.time() if now is None else now
        if not in_hours(self.hours, datetime.fromtimestamp(now)):
            return f"outside the gate hours {self.hours_text}"
        if now - self._last_open < self.cooldown:
            return f"the gate was opened {int(now - self._last_open)} s ago (cooldown)"
        return None

    def __call__(self, result: dict, _jpeg: bytes | None = None) -> None:
        if not self.enabled:
            return
        ev = result.get("event_id", "")
        with self._lock:
            if ev and ev in self._events:
                return  # one opening per car visit
            why = self.decide(result)
            if why == "":
                return
            if why is not None:
                self._note(result, "not opened", why)
                return
            self._last_open = time.time()
            if ev:
                self._events.add(ev)
                if len(self._events) > 500:
                    self._events.clear()
        if self.threaded:
            threading.Thread(target=self._open_for, args=(result,), daemon=True, name="gate").start()
        else:
            self._open_for(result)

    def _open_for(self, result: dict) -> None:
        ok = self.open()
        self._note(result, "opened" if ok else "failed", "" if ok else self.last_error[:160])
        if ok and self.notify and self.notifier is not None and self.notifier.enabled:
            who = result.get("name") or result.get("display", "")
            self.notifier.send("🚪 Gate opened", f"For {who} ({result.get('display', '')})"
                               f" · {result.get('camera', '')} {datetime.now():%H:%M}")

    # ------------------------------------------------------------- acting
    def _request(self, method: str, path: str, body: dict | None = None) -> tuple[int, str]:
        req = urllib.request.Request(
            self.api + path, method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:  # noqa: S310 (fixed HA URL)
                return resp.status, resp.read().decode(errors="replace")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode(errors="replace")

    def _release(self, domain: str, entity: str) -> None:
        try:
            status, text = self._request("POST", f"/services/{domain}/turn_off", {"entity_id": entity})
        except (OSError, ValueError) as e:
            status, text = 0, str(e)
        if not 200 <= status < 300:
            self.last_error = f"Turning {entity} off again failed: {status} {text[:160]}"
            log.warning(self.last_error)

    def open(self) -> bool:
        """Open the gate now; True when Home Assistant accepted the call."""
        if not self.enabled:
            self.last_error = f"{self.entity or 'No gate'} isn't set up: choose one in My cars → Gate settings"
            return False
        if not self.token:
            self.last_error = "No Home Assistant API access (runs only as a Home Assistant add-on)"
            return False
        domain, service = ACTIONS[self.domain]
        try:
            status, text = self._request("POST", f"/services/{domain}/{service}",
                                         {"entity_id": self.entity})
        except (OSError, ValueError) as e:
            status, text = 0, str(e)
        if 200 <= status < 300:
            self.opened += 1
            self.last_error = ""
            if self.pulse:  # a relay: let go of the "button" after a moment
                t = threading.Timer(self.pulse, self._release, args=(domain, self.entity))
                t.daemon = True
                t.start()
            return True
        self.last_error = f"Home Assistant answered {status}: {text[:200]}"
        log.warning("Opening %s failed: %s", self.entity, self.last_error)
        return False
