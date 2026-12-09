"""Notifications through a Home Assistant notify entity or service.

Sends a short text message for each car (once per Frigate event), for example to a
WhatsApp notify entity such as ``notify.waha_me``. Uses the Home Assistant API through
the Supervisor (``homeassistant_api``), so no token has to be configured.

Which cars: ``notify_for``
  all     every car whose plate was read
  others  every car except your trusted plates (default)
  mine    only your trusted plates
  new     only plates seen for the first time
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime

log = logging.getLogger(__name__)

NOTIFY_FOR = ("all", "others", "mine", "new")


def _ago(seconds: float) -> str:
    m = int(seconds // 60)
    if m < 60:
        return f"{max(m, 1)} min ago"
    if m < 1440:
        return f"{m // 60} h ago"
    d = m // 1440
    return f"{d} day{'s' if d > 1 else ''} ago"


def format_message(r: dict) -> tuple[str, str]:
    """(title, message) for one read."""
    who = r.get("name") or ("Unknown car" if not r.get("seen_before") else "")
    title = f"🚗 {r.get('display') or r.get('number', '')}" + (f" · {who}" if who else "")
    lines = []
    when = datetime.fromtimestamp(float(r.get("arrived") or r.get("timestamp") or time.time()))
    cam = str(r.get("camera") or "").replace("_", " ").capitalize()
    lines.append(f"{cam} · arrived {when:%H:%M}".strip(" ·"))
    car = [r.get("make_model"), r.get("plate_colour") or r.get("vehicle_colour"), r.get("body_type")]
    if any(car):
        lines.append(" · ".join(c for c in car if c))
    if r.get("notes"):
        lines.append(f"📝 {r['notes']}")
    if r.get("known"):
        lines.append("✅ Your car (trusted)")
    elif r.get("looks_like"):
        lines.append(f"👁 Looks like {r['looks_like']}")
    if r.get("first_visit"):
        lines.append("🆕 First time seen")
    elif r.get("visits_before"):
        last = r.get("last_visit")
        n = r["visits_before"]
        lines.append(("Seen once before" if n == 1 else f"Seen {n} times before")
                     + (f", last {_ago(time.time() - float(last))}" if last else ""))
    if r.get("possible"):
        lines.append("Could be: " + ", ".join(p["plate"] for p in r["possible"]))
    return title, "\n".join(lines)


def wanted(r: dict, notify_for: str) -> bool:
    if notify_for == "all":
        return True
    if notify_for == "mine":
        return bool(r.get("known"))
    if notify_for == "new":
        return bool(r.get("first_visit"))
    return not r.get("known")  # others


class Notifier:
    """A publisher: called with each published read, sends at most one message per event
    and per plate within ``cooldown`` seconds (a parked car doesn't repeat)."""

    def __init__(self, target: str, notify_for: str = "others", cooldown_min: float = 10,
                 api: str | None = None, token: str | None = None, settle: float = 4) -> None:
        self.target = (target or "").strip()
        self.notify_for = notify_for if notify_for in NOTIFY_FOR else "others"
        self.cooldown = float(cooldown_min) * 60
        self.api = api or "http://supervisor/core/api"
        self.token = token if token is not None else os.environ.get("SUPERVISOR_TOKEN", "")
        self._events: dict[str, float] = {}
        self._plates: dict[str, float] = {}
        self._pending: dict[str, dict] = {}
        self.settle = settle
        self._lock = threading.Lock()
        self._entity: bool | None = None  # notify entity (new style) or legacy service
        self.sent = 0
        self.last_error = ""

    @property
    def enabled(self) -> bool:
        return bool(self.target)

    # ------------------------------------------------------------ deciding
    def __call__(self, result: dict, _jpeg: bytes | None = None) -> None:
        """Publisher hook. A read made while the car is still moving can be revised, so
        it is held for ``settle`` seconds and the latest read of the event is sent; the
        final read of an event is sent at once."""
        if not self.enabled:
            return
        ev = result.get("event_id", "")
        with self._lock:
            if ev in self._events:
                return  # one message per car visit
            first = ev not in self._pending
            self._pending[ev] = dict(result)
        if result.get("final"):
            self._flush(ev)
        elif first:
            t = threading.Timer(self.settle, self._flush, args=(ev,))
            t.daemon = True
            t.start()

    def _flush(self, ev: str) -> None:
        now = time.time()
        with self._lock:
            result = self._pending.pop(ev, None)
            if result is None or ev in self._events:
                return
            self._events[ev] = now
            for d in (self._events, self._plates):  # keep these small
                for k in [k for k, t in d.items() if now - t > max(self.cooldown, 3600)]:
                    d.pop(k, None)
            if not wanted(result, self.notify_for):
                return
            key = result.get("key", "")
            last = self._plates.get(key)
            if last and now - last < self.cooldown:
                return  # the same car again within the cooldown
            self._plates[key] = now
        title, message = format_message(result)
        if self.settle:
            threading.Thread(target=self.send, args=(title, message), daemon=True,
                             name="notify").start()
        else:  # tests
            self.send(title, message)

    # ------------------------------------------------------------- sending
    def _request(self, method: str, path: str, body: dict | None = None) -> tuple[int, str]:
        req = urllib.request.Request(
            self.api + path, method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:  # noqa: S310 (fixed HA URL)
                return resp.status, resp.read().decode(errors="replace")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode(errors="replace")

    def send(self, title: str, message: str) -> bool:
        """Send now; returns True when Home Assistant accepted it."""
        if not self.token:
            self.last_error = "No Home Assistant API access (runs only as a Home Assistant add-on)"
            log.warning("Notification not sent: %s", self.last_error)
            return False
        name = self.target.removeprefix("notify.")
        try:
            if self._entity is None:  # notify.x entity (e.g. WhatsApp) or a legacy notify service
                status, _ = self._request("GET", f"/states/notify.{name}")
                self._entity = status == 200
            if self._entity:
                status, text = self._request("POST", "/services/notify/send_message", {
                    "entity_id": f"notify.{name}", "title": title, "message": message})
            else:
                status, text = self._request("POST", f"/services/notify/{name}",
                                             {"title": title, "message": message})
        except (OSError, ValueError) as e:
            status, text = 0, str(e)
        if 200 <= status < 300:
            self.sent += 1
            self.last_error = ""
            log.info("Notification sent to notify.%s: %s", name, title)
            return True
        self.last_error = f"Home Assistant answered {status}: {text[:200]}"
        log.warning("Notification to notify.%s failed: %s", name, self.last_error)
        self._entity = None  # look again next time (entity renamed, integration reloaded)
        return False
