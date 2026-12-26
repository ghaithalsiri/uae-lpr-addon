"""Notifications through a Home Assistant notify entity or service.

Sends a short message for each car (once per Frigate event):

* with the car's picture straight to WhatsApp through the WAHA API (``waha_url``,
  ``waha_api_key``, ``waha_chat_ids``), and/or
* as text to a Home Assistant notify entity or service such as ``notify.waha_me``, through
  the Supervisor (``homeassistant_api``), so no token has to be configured. When WAHA is
  set up too, this is the fallback used if the picture can't be sent.

Which cars: ``notify_for``
  all     every car whose plate was read
  others  every car except your trusted plates (default)
  mine    only your trusted plates
  new     only plates seen for the first time
"""

from __future__ import annotations

import base64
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
    if r.get("unsure"):
        lines.append("⚠️ Unsure read: check it in Review")
    if r.get("guest"):
        until = datetime.fromtimestamp(float(r.get("guest_until") or 0))
        lines.append(f"🎟 Guest pass, valid until {until:%d/%m %H:%M}")
    elif r.get("known"):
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


def waha_base(url: str) -> str:
    """``http://host:3000`` from a base URL or a full ``.../api/sendImage`` URL."""
    url = (url or "").strip().rstrip("/")
    for tail in ("/api/sendImage", "/api/sendText", "/api"):
        url = url.removesuffix(tail)
    return url


def chat_id(c: str) -> str:
    """``971501234567@c.us`` from a phone number (+971 50 123 4567) or a WhatsApp chat id."""
    c = str(c).strip()
    if "@" in c:
        return c
    digits = "".join(ch for ch in c if ch.isdigit())
    if len(digits) == 10 and digits.startswith("05"):
        digits = "971" + digits[1:]  # a UAE mobile written locally: 050 123 4567
    digits = digits.lstrip("0")  # 00971… → 971…
    return f"{digits}@c.us" if digits else ""


def wanted(r: dict, notify_for: str) -> bool:
    # A guest is trusted for the gate, but isn't one of your cars: told about as "others".
    mine = bool(r.get("known")) and not r.get("guest")
    if notify_for == "all":
        return True
    if notify_for == "mine":
        return mine
    if notify_for == "new":
        return bool(r.get("first_visit"))
    return not mine  # others


class Notifier:
    """A publisher: called with each published read, sends at most one message per event
    and per plate within ``cooldown`` seconds (a parked car doesn't repeat)."""

    def __init__(self, target: str, notify_for: str = "others", cooldown_min: float = 10,
                 api: str | None = None, token: str | None = None, settle: float = 2.5,
                 waha_url: str = "", waha_api_key: str = "", waha_session: str = "default",
                 waha_chat_ids: list | None = None) -> None:
        self.target = (target or "").strip()
        self.waha_url = waha_base(waha_url)
        self.waha_key = (waha_api_key or "").strip()
        self.waha_session = (waha_session or "default").strip()
        self.chats = [c for c in (chat_id(c) for c in (waha_chat_ids or [])) if c]
        # set by main: the saved car picture (JPEG) of a read, and the latest one for tests
        self.image_for = lambda result: None
        self.latest_image = lambda: None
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
        self.recent: deque = deque(maxlen=15)  # what happened to each car, for the UI

    def note(self, plate: str, camera: str, status: str, reason: str = "") -> None:
        """Remember (and log) what happened to one car: sent, skipped or failed."""
        self.recent.appendleft({"ts": time.time(), "plate": plate, "camera": camera,
                                "status": status, "reason": reason})
        log.info("Notification %s: %s%s", status, plate or camera, f" ({reason})" if reason else "")

    @property
    def waha(self) -> bool:
        return bool(self.waha_url and self.chats)

    @property
    def enabled(self) -> bool:
        return bool(self.target) or self.waha

    def describe(self) -> str:
        parts = []
        if self.waha:
            n = len(self.chats)
            parts.append(f"WhatsApp (WAHA) with picture to {n} chat{'s' if n > 1 else ''}")
        if self.target:
            name = self.target if self.target.startswith("notify.") else f"notify.{self.target}"
            parts.append(("text fallback " if self.waha else "") + name)
        return ", ".join(parts)

    # ------------------------------------------------------------ deciding
    def __call__(self, result: dict, _jpeg: bytes | None = None) -> None:
        """Publisher hook. A read made while the car is still moving can be revised, so
        it is held for ``settle`` seconds and the latest read of the event is sent; the
        final read of an event, and your own car read in full, are sent at once."""
        if not self.enabled:
            return
        ev = result.get("event_id", "")
        with self._lock:
            if ev in self._events:
                return  # one message per car visit
            first = ev not in self._pending
            self._pending[ev] = dict(result, _jpeg=_jpeg)
        if result.get("final") or (result.get("known") and result.get("match") in ("exact", "alias")):
            self._flush(ev)  # final, or your car read in full: nothing left to revise
        elif first:
            t = threading.Timer(self.settle, self._flush, args=(ev,))
            t.daemon = True
            t.start()

    def update(self, ev: str, **fields) -> None:
        """Add what was learned after a read was published (the body type) to its
        message, if it is still waiting to be sent."""
        with self._lock:
            if ev in self._pending:
                pending = self._pending[ev]
                pending.update({k: v for k, v in fields.items() if not pending.get(k)})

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
            plate, cam = result.get("display", ""), result.get("camera", "")
            if not wanted(result, self.notify_for):
                why = {"others": "your car; notify_for is others", "mine": "not one of your cars",
                       "new": "seen before; notify_for is new"}.get(self.notify_for, "")
                self.note(plate, cam, "skipped", why)
                return
            key = result.get("key", "")
            last = self._plates.get(key)
            if last and now - last < self.cooldown:
                self.note(plate, cam, "skipped",
                          f"same plate {int((now - last) // 60)} min ago (notify_cooldown)")
                return  # the same car again within the cooldown
            self._plates[key] = now
        title, message = format_message(result)
        if self.settle:
            threading.Thread(target=self._send_result, args=(result, title, message),
                             daemon=True, name="notify").start()
        else:  # tests
            self._send_result(result, title, message)

    def _send_result(self, result: dict, title: str, message: str) -> None:
        image = None
        if self.waha:
            try:
                image = self.image_for(result) or result.get("_jpeg")
            except Exception:  # noqa: BLE001
                log.exception("Reading the car picture failed")
                image = result.get("_jpeg")
        ok = self.send(title, message, image)
        self.note(result.get("display", ""), result.get("camera", ""), "sent" if ok else "failed",
                  ("" if ok else self.last_error[:160]) + (" · unsure read" if result.get("unsure") else ""))

    def send_test(self) -> bool:
        title, message = "🚗 UAE Plate Recognition", "Test notification: notifications for cars are working."
        image = None
        if self.waha:
            try:
                image = self.latest_image()
            except Exception:  # noqa: BLE001
                image = None
            if image:
                message += "\nThis is the last car that was read."
        return self.send(title, message, image)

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

    def send(self, title: str, message: str, image: bytes | None = None) -> bool:
        """Send now (WAHA first when set up, else or on failure the notify entity);
        returns True when it was accepted."""
        if self.waha:
            if self._send_waha(title, message, image):
                return True
            if not self.target:
                return False
            waha_error = self.last_error
            ok = self._send_ha(title, message + "\n⚠️ The picture could not be sent.")
            self.last_error = waha_error if ok else f"{waha_error}; {self.last_error}"
            return ok
        return self._send_ha(title, message)

    def _waha_request(self, path: str, body: dict) -> tuple[int, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.waha_key:
            headers["X-Api-Key"] = self.waha_key
        req = urllib.request.Request(self.waha_url + path, method="POST",
                                     data=json.dumps(body).encode(), headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 (user's WAHA)
                return resp.status, resp.read().decode(errors="replace")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode(errors="replace")

    def share(self, text: str, image: bytes | None, to: str = "") -> bool:
        """Send a read you share from the panel through WAHA: to a number or chat id, or
        (empty) to waha_chat_ids. The text is sent as written, the picture with it."""
        chats = [chat_id(to)] if str(to).strip() else list(self.chats)
        chats = [c for c in chats if c]
        if not (self.waha_url and chats):
            self.last_error = "Set waha_url (and waha_chat_ids, or type a number) to send through WhatsApp"
            return False
        return self._send_waha("", text, image, chats=chats, what="shared read")

    def _send_waha(self, title: str, message: str, image: bytes | None,
                   chats: list[str] | None = None, what: str = "notification") -> bool:
        text = f"*{title}*\n\n{message}" if title else message  # WhatsApp bold
        errors = []
        for i, chat in enumerate(self.chats if chats is None else chats):
            if i:
                time.sleep(1)  # WhatsApp dislikes bursts
            if image:
                path, body = "/api/sendImage", {
                    "session": self.waha_session, "chatId": chat, "caption": text,
                    "file": {"mimetype": "image/jpeg", "filename": f"car_{int(time.time())}.jpg",
                             "data": base64.b64encode(image).decode()}}
            else:
                path, body = "/api/sendText", {"session": self.waha_session, "chatId": chat,
                                               "text": text}
            try:
                status, answer = self._waha_request(path, body)
            except (OSError, ValueError) as e:
                status, answer = 0, str(e)
            if not 200 <= status < 300:
                errors.append(f"WAHA answered {status} for {chat.split('@')[0][-4:].rjust(8, '•')}: "
                              f"{answer[:200]}")
        if errors:
            self.last_error = "; ".join(errors)
            log.warning("WhatsApp (WAHA) %s failed: %s", what, self.last_error)
            return False
        self.sent += 1
        self.last_error = ""
        log.info("WhatsApp (WAHA) %s sent%s: %s", what, " with picture" if image else "",
                 title or message.split("\n", 1)[0])
        return True

    def _send_ha(self, title: str, message: str) -> bool:
        """Send through Home Assistant; returns True when it accepted it."""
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
