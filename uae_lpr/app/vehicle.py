"""Car colour from the vehicle picture Frigate's box gives us.

The make and model can't be told reliably from a camera picture without a
large model, so those come from the details you enter for a plate; the colour
is measured on every read so you can search and filter by it.
"""

from __future__ import annotations

import cv2
import numpy as np

COLOURS = ["white", "silver", "grey", "black", "red", "orange", "yellow", "gold",
           "green", "blue", "purple", "brown"]


def vehicle_colour(car_bgr: np.ndarray | None) -> str | None:
    """Main body colour of the car, or None if the picture is unusable.

    Uses the middle of Frigate's box (bonnet, doors, bumper), which leaves out
    most of the road, the sky and the windows. Night (infrared) pictures have
    no colour: they are only ever white/silver/grey/black, so None is
    returned for them rather than a guess.
    """
    if car_bgr is None or car_bgr.size == 0 or car_bgr.ndim != 3:
        return None
    h, w = car_bgr.shape[:2]
    if h < 24 or w < 24:
        return None
    img = cv2.resize(car_bgr, (160, max(16, int(h * 160 / w))), interpolation=cv2.INTER_AREA)
    if _is_greyscale(img):
        return None  # infrared night picture
    hh, ww = img.shape[:2]
    body = img[int(hh * 0.35): int(hh * 0.85), int(ww * 0.15): int(ww * 0.85)]
    hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    hue, sat, val = hsv[:, 0] * 2, hsv[:, 1] / 255, hsv[:, 2] / 255  # hue in degrees
    colourful = (sat > 0.38) & (val > 0.22)
    if colourful.mean() > 0.28:
        hues = hue[colourful]
        # Circular histogram of hues; the largest bin wins.
        hist, edges = np.histogram(hues, bins=36, range=(0, 360))
        hist = hist + np.roll(hist, 1) + np.roll(hist, -1)
        peak = (edges[int(np.argmax(hist))] + 5) % 360
        v = float(np.median(val[colourful]))
        s = float(np.median(sat[colourful]))
        return _hue_name(peak, v, s)
    # Grey scale cars: judge by the brightest panels (shadows, the grille and
    # the gaps between panels would make every white car look grey).
    grey_val = val[~colourful] if (~colourful).any() else val
    v = float(np.percentile(grey_val, 85))
    if v >= 0.70:
        return "white"
    if v >= 0.54:
        return "silver"
    if v >= 0.30:
        return "grey"
    return "black"


def _is_greyscale(img: np.ndarray) -> bool:
    b, g, r = (img[..., i].astype(np.int16) for i in range(3))
    return float(np.mean(np.abs(b - g) + np.abs(g - r))) < 4.0


def _hue_name(hue: float, v: float, s: float) -> str:
    if hue < 15 or hue >= 340:
        return "red" if v > 0.3 else "brown"
    if hue < 40:
        return "orange" if v > 0.55 else "brown"
    if hue < 52:
        return "gold" if s < 0.65 else "yellow"
    if hue < 70:
        return "yellow"
    if hue < 165:
        return "green"
    if hue < 255:
        return "blue"
    return "purple"
