"""Sharing a read: a WhatsApp text with the car's details and a picture of its plate."""

from __future__ import annotations

from datetime import datetime

import cv2
import numpy as np

from .uae_plates import UNKNOWN, Plate

SHARE_WIDTH = 720  # the plate picture is enlarged to this width (WhatsApp shows ~this)


def share_text(r: dict, visits: dict | None = None) -> str:
    """The message for one read (a row of Storage.read_details), WhatsApp formatting."""
    plate = Plate(r.get("code") or "", r.get("number") or "", r.get("emirate") or UNKNOWN)
    name = r.get("plate_name") or r.get("known_name") or ""
    lines = [f"*🚗 {plate.display}*" + (f" · {name}" if name else "")]
    colour = r.get("plate_colour") or r.get("vehicle_colour")
    car = [r.get("make_model"), colour, r.get("plate_body") or r.get("body_type")]
    if any(car):
        lines.append(" · ".join(str(c) for c in car if c))
    if r.get("notes"):
        lines.append(f"📝 {r['notes']}")
    when = datetime.fromtimestamp(float(r.get("ts") or 0))
    seen = f"📍 {str(r.get('camera') or 'upload').replace('_', ' ').capitalize()} · {when:%d/%m/%Y %H:%M}"
    if r.get("departed"):
        left = datetime.fromtimestamp(float(r["departed"]))
        seen += f", left {left:%H:%M}" if left.date() == when.date() else f", left {left:%d/%m %H:%M}"
    lines.append(seen)
    if visits and visits.get("visits"):
        n = int(visits["visits"])
        if n <= 1:
            lines.append("🆕 Seen once")
        else:
            first = datetime.fromtimestamp(float(visits["first"])) if visits.get("first") else None
            lines.append(f"🔁 Seen {n} times" + (f" since {first:%d/%m/%Y}" if first else ""))
    status = {"confirmed": "✅ checked", "corrected": "✅ corrected by hand"}.get(r.get("status") or "")
    conf = r.get("confidence")
    lines.append(" · ".join(x for x in (
        f"Read {round(float(conf) * 100)}% sure" if conf is not None and not status else "", status or "") if x))
    return "\n".join(x for x in lines if x)


def share_image(plate_jpeg: bytes | None, vehicle_jpeg: bytes | None = None,
                caption: str = "") -> bytes | None:
    """The plate picture enlarged (sharp enough to read on a phone) with the plate written
    under it; the car picture when there is no plate picture."""
    img = _decode(plate_jpeg)
    if img is None:
        car = _decode(vehicle_jpeg)
        return _encode(car) if car is not None else None
    h, w = img.shape[:2]
    scale = SHARE_WIDTH / max(w, 1)
    img = cv2.resize(img, (SHARE_WIDTH, max(1, round(h * scale))),
                     interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    pad = 24
    parts = [_border(img, pad)]
    text = caption.encode("ascii", "ignore").decode().strip()  # cv2 draws ASCII only
    if text:
        bar = np.full((84, SHARE_WIDTH + 2 * pad, 3), 255, np.uint8)
        font, size, thick = cv2.FONT_HERSHEY_DUPLEX, 1.6, 2
        (tw, th), _ = cv2.getTextSize(text, font, size, thick)
        while tw > bar.shape[1] - 2 * pad and size > 0.6:
            size -= 0.1
            (tw, th), _ = cv2.getTextSize(text, font, size, thick)
        cv2.putText(bar, text, ((bar.shape[1] - tw) // 2, (bar.shape[0] + th) // 2 - 6),
                    font, size, (20, 20, 20), thick, cv2.LINE_AA)
        parts.append(bar)
    return _encode(np.vstack(parts))


def _border(img: np.ndarray, pad: int) -> np.ndarray:
    return cv2.copyMakeBorder(img, pad, pad // 2, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def _decode(data: bytes | None) -> np.ndarray | None:
    if not data:
        return None
    try:
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None


def _encode(img: np.ndarray) -> bytes | None:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return buf.tobytes() if ok else None
