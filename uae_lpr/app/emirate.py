"""Emirate identification that learns from your confirmations.

The Latin OCR cannot read "DUBAI" or the emirate logo, but every emirate's
plate looks different. Two signals are used:

* Built-in: Ajman plates carry red "AJMAN" writing and Abu Dhabi plates a red
  logo; no other emirate's plate has red on it (``red_mark``). This works
  from the first car, before anything has been learned.
* Learned: a small colour/layout descriptor of each plate crop, classified
  with weighted k-nearest neighbours against plates whose emirate you
  confirmed (or that matched a known plate).

Both are combined with the grammar prior: a numeric code can only be Abu Dhabi
or Sharjah, a two-letter code only Dubai, and so on.
"""

from __future__ import annotations

import threading

import cv2
import numpy as np

from .uae_plates import EMIRATES, UNKNOWN

FEATURE_VERSION = 1
_W, _H = 96, 32


def plate_features(crop_bgr: np.ndarray) -> list[float]:
    """Compact, illumination-tolerant colour/layout descriptor of a plate."""
    img = cv2.resize(crop_bgr, (_W, _H), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    feats: list[np.ndarray] = []
    # Global hue histogram weighted by saturation (colour content).
    h = hsv[..., 0].astype(np.float32)
    s = hsv[..., 1].astype(np.float32) / 255.0
    v = hsv[..., 2].astype(np.float32) / 255.0
    hist, _ = np.histogram(h, bins=12, range=(0, 180), weights=s)
    feats.append(hist / (hist.sum() + 1e-6))
    # Grid of regions: mean saturation / value / colourfulness per cell captures
    # where coloured bands and boxes sit (top band, left box, right logo...).
    for rows, cols in ((2, 1), (1, 4), (3, 6)):
        for r in range(rows):
            for c in range(cols):
                ys = slice(r * _H // rows, (r + 1) * _H // rows)
                xs = slice(c * _W // cols, (c + 1) * _W // cols)
                cell_s, cell_v, cell_h = s[ys, xs], v[ys, xs], h[ys, xs]
                # Dominant hue as unit vector so red wraps around correctly.
                ang = cell_h * (2 * np.pi / 180.0)
                hx = float((np.cos(ang) * cell_s).mean())
                hy = float((np.sin(ang) * cell_s).mean())
                feats.append(np.array([cell_s.mean(), cell_v.mean(), hx, hy], np.float32))
    vec = np.concatenate(feats).astype(np.float32)
    vec -= vec.mean()
    norm = np.linalg.norm(vec)
    return (vec / norm if norm else vec).tolist()


# Emirates whose plates have red marks: Ajman's red "AJMAN", Abu Dhabi's red logo.
RED_MARK_EMIRATES = {"AJM", "AUH"}
RED_MARK_MIN = 0.01  # share of the plate covered by red


def red_mark(crop_bgr: np.ndarray) -> float:
    """Share of the plate's area covered by saturated red marks.

    Only pixels inside the plate itself count (the convex hull of the largest
    white region), so a red car around the plate is not a mark. The crop is
    white-balanced on its brightest pixels first, so a colour cast from street
    lights is not one either. Night (infrared) pictures have no colour and
    simply give 0.
    """
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.ndim != 3:
        return 0.0
    img = crop_bgr
    h, w = img.shape[:2]
    if w > 240:
        img = cv2.resize(img, (240, max(8, int(h * 240 / w))), interpolation=cv2.INTER_AREA)
    f = img.astype(np.float32)
    lum = f.mean(axis=2)
    ref = np.median(f[lum >= np.percentile(lum, 70)], axis=0) + 1e-3
    f = np.clip(f * (ref.mean() / ref), 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    hue, sat, val = (hsv[..., i].astype(np.int16) for i in range(3))
    white = ((sat < 70) & (val > 110)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(white, 8)
    if n < 2:
        return 0.0
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[i, cv2.CC_STAT_AREA] < 0.12 * white.size:
        return 0.0  # no clear white plate in view
    contours, _ = cv2.findContours((labels == i).astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    hull = np.zeros_like(white)
    cv2.fillPoly(hull, [cv2.convexHull(max(contours, key=cv2.contourArea))], 1)
    hull = cv2.erode(hull, np.ones((3, 3), np.uint8))
    area = float(hull.sum())
    if area <= 0:
        return 0.0
    red = (sat > 110) & (val > 60) & (hull > 0) & ((hue <= 8) | (hue >= 165))
    return float(red.sum()) / area


def red_mark_emirate(marks: list[float], allowed: set[str]) -> str | None:
    """The emirate the red marks point to, if the frames agree and the plate
    grammar leaves exactly one red-marked emirate (Ajman for a letter code,
    Abu Dhabi for a number code)."""
    marks = [m for m in marks if m is not None]
    if not marks:
        return None
    hits = sum(1 for m in marks if m >= RED_MARK_MIN)
    if hits == 0 or hits < 0.4 * len(marks):
        return None
    options = RED_MARK_EMIRATES & set(allowed)
    return next(iter(options)) if len(options) == 1 else None


class EmirateClassifier:
    def __init__(self, k: int = 7, min_samples: int = 3) -> None:
        self.k = k
        self.min_samples = min_samples
        self._x: list[np.ndarray] = []
        self._y: list[str] = []
        self._lock = threading.Lock()

    def add(self, features: list[float], emirate: str) -> None:
        if emirate not in EMIRATES or not features:
            return
        with self._lock:
            self._x.append(np.asarray(features, np.float32))
            self._y.append(emirate)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for y in self._y:
            out[y] = out.get(y, 0) + 1
        return out

    def visual_probs(self, features: list[float] | None) -> dict[str, float]:
        """kNN posterior over emirates (empty if not enough training data)."""
        with self._lock:
            if features is None or len(self._y) < self.min_samples:
                return {}
            x = np.stack(self._x)
            labels = list(self._y)
        q = np.asarray(features, np.float32)
        if x.shape[1] != q.shape[0]:
            return {}
        sims = x @ q
        idx = np.argsort(-sims)[: self.k]
        votes: dict[str, float] = {}
        for i in idx:
            w = max(0.0, float(sims[i])) ** 2 + 1e-3
            votes[labels[i]] = votes.get(labels[i], 0.0) + w
        total = sum(votes.values())
        return {k: v / total for k, v in votes.items()}

    def predict(
        self,
        features: list[float] | None,
        allowed: set[str],
        default: str = UNKNOWN,
        min_confidence: float = 0.6,
    ) -> tuple[str, float]:
        """Return (emirate, confidence). ``allowed`` comes from the plate grammar."""
        allowed = set(allowed) or set(EMIRATES)
        if len(allowed) == 1:
            return next(iter(allowed)), 1.0
        probs = self.visual_probs(features)
        if probs:
            # Grammar prior: zero out impossible emirates, keep a floor elsewhere.
            post = {e: probs.get(e, 0.0) + 0.02 for e in allowed}
            total = sum(post.values())
            best = max(post, key=post.get)
            conf = post[best] / total
            if conf >= min_confidence:
                return best, conf
        if default in allowed:
            return default, 0.5
        return UNKNOWN, 0.0
