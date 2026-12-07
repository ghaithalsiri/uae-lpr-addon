"""Emirate identification that learns from your confirmations.

The Latin OCR cannot read "دبي" / "DUBAI" or the emirate logo, but every
emirate's plate looks different: Sharjah's orange band, Abu Dhabi's red
category box, Dubai's logo panel, etc. We extract a small colour/layout
descriptor from each plate crop and classify it with weighted k-nearest
neighbours against plates whose emirate you confirmed (or that matched a
known plate). The visual vote is combined with the grammar prior: a numeric
code can only be Abu Dhabi or Sharjah, a two-letter code only Dubai, and so on.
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
