"""Open a gate for your cars, through Home Assistant.

A publisher like the notifier: for each published read it opens ``gate_entity`` when
the read is one of your trusted plates (``known``) switched on for the gate in My cars,
seen by one of ``gate_cameras``, within ``gate_hours``, and not right after the last
opening. ``gate_strict`` requires the full plate (code and number) to be read.

The entity's domain decides the action: cover.open_cover, switch/input_boolean/script
turn_on, button/input_button press, lock.unlock.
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
    "input_boolean": ("input_boolean", "turn_on"),
    "script": ("script", "turn_on"),
    "button": ("button", "press"),
    "input_button": ("input_button", "press"),
    "lock": ("lock", "unlock"),
}
STRICT_MATCHES = ("exact", "alias")  # the whole plate was read (or a misread you taught)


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
        return mins[0], mins[1]
    except ValueError:
        log.warning("gate_hours %r not understood (use e.g. 05:30-23:00): any time", text)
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
        self.entity = (entity or "").strip()
        self.cameras = {str(c).strip().lower().removeprefix("camera.") for c in cameras or [] if str(c).strip()}
        self.hours_text = (hours or "").strip()
        self.hours = parse_hours(self.hours_text)
        self.strict = bool(strict)
        self.cooldown = float(cooldown)
        self.notify = bool(notify)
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

    @property
    def domain(self) -> str:
        return self.entity.split(".", 1)[0] if "." in self.entity else ""

    @property
    def enabled(self) -> bool:
        return self.domain in ACTIONS

    def describe(self) -> dict:
        return {"enabled": self.enabled, "entity": self.entity,
                "cameras": sorted(self.cameras), "hours": self.hours_text if self.hours else "",
                "strict": self.strict, "cooldown": self.cooldown, "opened": self.opened,
                "last_error": self.last_error, "recent": list(self.recent),
                "error": "" if self.enabled or not self.entity else
                f"{self.entity}: use a cover, switch, button, lock, script or input_boolean"}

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
            return f"camera {result.get('camera')} isn't one of gate_cameras"
        if self.strict and result.get("match") not in STRICT_MATCHES:
            return f"only part of the plate was read (match: {result.get('match')}); gate_strict is on"
        now = time.time() if now is None else now
        if not in_hours(self.hours, datetime.fromtimestamp(now)):
            return f"outside gate_hours {self.hours_text}"
        if now - self._last_open < self.cooldown:
            return f"the gate was opened {int(now - self._last_open)} s ago (gate_cooldown)"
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

    def open(self) -> bool:
        """Open the gate now; True when Home Assistant accepted the call."""
        if not self.enabled:
            self.last_error = f"gate_entity {self.entity!r} isn't a cover, switch, button, lock or script"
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
            return True
        self.last_error = f"Home Assistant answered {status}: {text[:200]}"
        log.warning("Opening %s failed: %s", self.entity, self.last_error)
        return False
