"""Health watchdog: tells you on WhatsApp / HA when the add-on stops working.

Checks (every minute):
  mqtt     the MQTT broker has been disconnected for 5 minutes
  frigate  Frigate's API failed twice in a row (polled every 5 minutes)
  quiet    no car events from Frigate for `quiet_hours` (a camera or Frigate stopped)
  errors   5 or more errors logged within 10 minutes

A problem is sent once, again every 6 hours while it lasts, and "recovered" when it ends.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field

log = logging.getLogger("uae_lpr.health")

MQTT_GRACE = 5 * 60
FRIGATE_POLL = 5 * 60
FRIGATE_FAILS = 2
ERROR_WINDOW = 10 * 60
ERROR_COUNT = 5
REPEAT = 6 * 3600
TICK = 60

TITLES = {
    "mqtt": "MQTT disconnected",
    "frigate": "Frigate unreachable",
    "quiet": "No cars from Frigate",
    "errors": "Repeated errors",
}

LABELS = {"mqtt": "MQTT", "frigate": "Frigate", "quiet": "Cars arriving", "errors": "Errors"}


class ErrorCounter(logging.Handler):
    """Counts ERROR records (and keeps the last message) for the watchdog."""

    def __init__(self, clock=time.time) -> None:
        super().__init__(level=logging.ERROR)
        self.clock = clock
        self.times: deque[float] = deque(maxlen=200)
        self.last = ""
        self._lock2 = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage().splitlines()[0][:200]
        except Exception:  # noqa: BLE001
            msg = str(record.msg)[:200]
        with self._lock2:
            self.times.append(self.clock())
            self.last = f"[{record.name}] {msg}"

    def recent(self, now: float, window: float = ERROR_WINDOW) -> int:
        with self._lock2:
            return sum(1 for t in self.times if now - t <= window)


@dataclass
class Check:
    ok: bool = True
    detail: str = ""
    since: float = 0.0          # when the current state started
    alerted: float = 0.0        # when we last sent a problem message (0 = not alerted)
    extra: dict = field(default_factory=dict)


class Watchdog:
    def __init__(self, bridge, notifier=None, errors: ErrorCounter | None = None,
                 quiet_hours: float = 24, enabled: bool = True, clock=time.time) -> None:
        self.bridge = bridge
        self.notifier = notifier
        self.errors = errors
        self.quiet_hours = float(quiet_hours or 0)
        self.enabled = enabled
        self.clock = clock
        self.started = clock()
        self.checks: dict[str, Check] = {k: Check(since=self.started) for k in TITLES}
        self._frigate_next = 0.0
        self._frigate_fails = 0
        self._disconnected_at: float | None = self.started  # until the first connect
        self._stop = threading.Event()

    # ------------------------------------------------------------------ checks
    def _mqtt(self, now: float) -> tuple[bool, str]:
        if getattr(self.bridge, "connected", False):
            self._disconnected_at = None
            return True, "connected"
        if self._disconnected_at is None:
            self._disconnected_at = now
        down = now - self._disconnected_at
        if down < MQTT_GRACE:
            return True, "connecting"
        return False, f"Not connected to the MQTT broker for {_dur(down)}: no cars are being read."

    def _frigate(self, now: float) -> tuple[bool, str] | None:
        if now < self._frigate_next:
            return None  # keep the last state between polls
        self._frigate_next = now + FRIGATE_POLL
        try:
            self.bridge.frigate.cameras()
            self._frigate_fails = 0
            return True, "reachable"
        except Exception as exc:  # noqa: BLE001
            self._frigate_fails += 1
            if self._frigate_fails < FRIGATE_FAILS:
                return None
            url = getattr(self.bridge.frigate, "base", "")
            return False, f"Frigate's API at {url} does not answer ({str(exc)[:120]})."

    def _quiet(self, now: float) -> tuple[bool, str]:
        if self.quiet_hours <= 0:
            return True, "off"
        last = getattr(self.bridge, "last_event", 0.0) or 0.0
        ref = max(last, self.started)
        quiet = now - ref
        if quiet < self.quiet_hours * 3600:
            return True, f"last car {_dur(now - last)} ago" if last else "waiting for the first car"
        if last:
            return False, f"No car events from Frigate for {_dur(quiet)}. Is the camera or Frigate working?"
        return False, (f"No car events from Frigate since the add-on started {_dur(quiet)} ago. "
                       "Check the camera, Frigate's MQTT settings and the add-on's cameras/labels options.")

    def _errors(self, now: float) -> tuple[bool, str]:
        if self.errors is None:
            return True, "off"
        n = self.errors.recent(now)
        if n < ERROR_COUNT:
            return True, f"{n} errors in the last 10 minutes"
        return False, f"{n} errors in the last 10 minutes. Last: {self.errors.last}"

    # -------------------------------------------------------------------- loop
    def tick(self) -> list[tuple[str, str, str]]:
        """Runs the checks; returns the messages sent as (check, title, body)."""
        now = self.clock()
        results = {"mqtt": self._mqtt(now), "frigate": self._frigate(now),
                   "quiet": self._quiet(now), "errors": self._errors(now)}
        sent = []
        for key, res in results.items():
            if res is None:
                continue
            ok, detail = res
            c = self.checks[key]
            if ok != c.ok:
                c.since = now
            c.ok, c.detail = ok, detail
            if not ok and (not c.alerted or now - c.alerted >= REPEAT):
                msg = (f"⚠️ {TITLES[key]}", detail)
                if self._send(*msg):
                    c.alerted = now
                    sent.append((key, *msg))
            elif ok and c.alerted:
                msg = (f"✅ {TITLES[key]}: recovered", "Working again.")
                self._send(*msg)
                c.alerted = 0.0
                sent.append((key, *msg))
        return sent

    def _send(self, title: str, body: str) -> bool:
        log.warning("Health: %s. %s", title, body) if title.startswith("⚠") else log.info("Health: %s", title)
        if not self.enabled or self.notifier is None or not getattr(self.notifier, "enabled", False):
            return True  # logged; nothing to send to
        try:
            return bool(self.notifier.send(f"UAE Plate Recognition: {title}", body))
        except Exception:  # noqa: BLE001
            log.debug("Health message not sent", exc_info=True)
            return False

    def status(self) -> dict:
        now = self.clock()
        return {
            "ok": all(c.ok for c in self.checks.values()),
            "watchdog": self.enabled,
            "uptime": now - self.started,
            "last_event": getattr(self.bridge, "last_event", 0.0) or None,
            "checks": {k: {"ok": c.ok, "title": TITLES[k], "label": LABELS[k], "detail": c.detail,
                           "since": c.since, "alerted": bool(c.alerted)}
                       for k, c in self.checks.items()},
        }

    def start(self) -> None:
        def run():
            while not self._stop.wait(TICK):
                try:
                    self.tick()
                except Exception:  # noqa: BLE001
                    log.debug("Health check failed", exc_info=True)
        threading.Thread(target=run, name="health", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()


def _dur(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 3600:
        return f"{seconds // 60} min"
    if seconds < 86400 * 2:
        h, m = divmod(seconds // 60, 60)
        return f"{h} h {m} min" if m else f"{h} h"
    return f"{seconds // 86400} days"
