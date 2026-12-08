"""Body type and appearance of a car, from one small model run per car.

MobileNetV2 (ImageNet) runs once on the car picture of each event (about
5-15 ms on a laptop CPU, two threads). It gives:

* the **body type**: ImageNet's vehicle classes grouped into car, SUV, pickup,
  van, bus, truck and motorcycle (approximate: ImageNet knows few car shapes);
* an **appearance fingerprint** (1280 numbers): pictures of the same car from the
  same camera are close, so your registered cars can be told apart when two of
  them share a plate number and the code wasn't read.

Without the model file (e.g. a development checkout) both are simply off.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

DEFAULT_MODEL = Path(os.environ.get("UAE_LPR_VEHICLE_MODEL", "/opt/uae_lpr/models/vehicle.onnx"))

# ImageNet class ids (0-based) grouped into body types. ImageNet has no "saloon" or
# "hatchback": those come out as estate, taxi, sports car or minivan, so all of
# these are "car". Parts (wheel, grille) are left out.
BODY_CLASSES: dict[str, tuple[int, ...]] = {
    # estate, taxi, limousine, Model T, convertible, racer, sports car, minivan
    "car": (436, 468, 627, 661, 511, 751, 817, 656),
    "SUV": (609,),                         # jeep / Land Rover
    "pickup": (717,),
    "van": (407, 654, 675, 734, 757),      # ambulance, minibus, moving van, police van, RV
    "bus": (779, 874),                     # school bus, trolleybus
    "truck": (555, 569, 864, 867),         # fire engine, garbage truck, tow truck, trailer truck
    "motorcycle": (665, 670),              # moped, scooter
}
BODY_TYPES = list(BODY_CLASSES)
BODY_MIN_VEHICLE = 0.25   # the classes above must hold this much of the picture's probability
BODY_MIN_SHARE = 0.45     # and the winning type this share of that

# Appearance: cosine similarity of two fingerprints (after removing the mean look).
APPEARANCE_MIN = 0.55     # the best of your cars must look at least this close
APPEARANCE_MARGIN = 0.08  # and this much closer than the next one
APPEARANCE_MIN_SAMPLES = 2
GALLERY_PER_PLATE = 30

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class VehicleModel:
    def __init__(self, path: str | Path | None = None, threads: int = 2) -> None:
        self.session = None
        self.ms = 0.0
        path = Path(path) if path else DEFAULT_MODEL
        if not path.exists():
            log.info("Vehicle model not found (%s): body type and appearance are off", path)
            return
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, int(threads))
            opts.inter_op_num_threads = 1
            self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
            self._outputs = [o.name for o in self.session.get_outputs()]
        except Exception:  # noqa: BLE001
            log.exception("Could not load the vehicle model: body type and appearance are off")
            self.session = None

    @property
    def available(self) -> bool:
        return self.session is not None

    def analyse(self, car_bgr: np.ndarray | None) -> tuple[str | None, float, np.ndarray | None]:
        """(body type or None, its confidence, appearance fingerprint or None)."""
        if self.session is None or car_bgr is None or car_bgr.size == 0 or min(car_bgr.shape[:2]) < 24:
            return None, 0.0, None
        t0 = time.perf_counter()
        logits, feats = self.session.run(self._outputs, {"input": _preprocess(car_bgr)})
        self.ms = (time.perf_counter() - t0) * 1000
        body, conf = body_type(logits[0])
        f = feats[0].astype(np.float32)
        return body, conf, f


def _preprocess(bgr: np.ndarray) -> np.ndarray:
    """Letterbox to 224x224 (keeps the car's shape), ImageNet normalisation, NCHW."""
    h, w = bgr.shape[:2]
    s = 224 / max(h, w)
    img = cv2.resize(bgr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    canvas = np.full((224, 224, 3), 124, np.uint8)
    y, x = (224 - img.shape[0]) // 2, (224 - img.shape[1]) // 2
    canvas[y:y + img.shape[0], x:x + img.shape[1]] = img
    rgb = canvas[:, :, ::-1].astype(np.float32) / 255.0
    return ((rgb - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)


def body_type(logits: np.ndarray) -> tuple[str | None, float]:
    p = np.exp(logits - logits.max())
    p /= p.sum()
    sums = {name: float(p[list(ids)].sum()) for name, ids in BODY_CLASSES.items()}
    total = sum(sums.values())
    if total < BODY_MIN_VEHICLE:
        return None, 0.0
    best = max(sums, key=sums.get)
    share = sums[best] / total
    return (best, round(share, 2)) if share >= BODY_MIN_SHARE else (None, 0.0)


def to_blob(f: np.ndarray | None) -> bytes | None:
    return None if f is None else np.asarray(f, np.float16).tobytes()


def from_blob(b: bytes | None) -> np.ndarray | None:
    if not b:
        return None
    return np.frombuffer(b, np.float16).astype(np.float32)


class AppearanceGallery:
    """Fingerprints of your plates' cars, from reads you confirmed or that matched exactly."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_key: dict[str, list[np.ndarray]] = {}
        self._sum: np.ndarray | None = None
        self._n = 0

    def add(self, key: str, f: np.ndarray | None) -> None:
        if f is None or not key:
            return
        f = np.asarray(f, np.float32)
        with self._lock:
            lst = self._by_key.setdefault(key, [])
            lst.append(f)
            del lst[:-GALLERY_PER_PLATE]
            self._sum = f.copy() if self._sum is None else self._sum + f
            self._n += 1

    def samples(self, key: str) -> int:
        return len(self._by_key.get(key, []))

    def _norm(self, f: np.ndarray) -> np.ndarray:
        # Remove the average look of cars on this camera so similarity reflects the
        # differences between cars, then scale to unit length.
        mean = self._sum / self._n if self._n >= 5 else 0.0
        v = np.asarray(f, np.float32) - mean
        return v / (np.linalg.norm(v) + 1e-6)

    def similarity(self, key: str, f: np.ndarray) -> float | None:
        """How closely ``f`` looks like the car of plate ``key``: mean of its 3 best matches."""
        with self._lock:
            refs = list(self._by_key.get(key, []))
            if len(refs) < APPEARANCE_MIN_SAMPLES:
                return None
            q = self._norm(f)
            sims = sorted((float(q @ self._norm(r)) for r in refs), reverse=True)
        return float(np.mean(sims[:3]))

    def pick(self, keys: list[str], f: np.ndarray | None) -> tuple[str | None, float]:
        """The plate among ``keys`` whose car ``f`` clearly looks like, else None."""
        if f is None or len(keys) < 2:
            return None, 0.0
        scores = {k: self.similarity(k, f) for k in keys}
        if any(s is None for s in scores.values()):
            return None, 0.0  # can't compare fairly without samples of every candidate
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        (best, s1), (_, s2) = ranked[0], ranked[1]
        if s1 >= APPEARANCE_MIN and s1 - s2 >= APPEARANCE_MARGIN:
            return best, round(s1, 3)
        return None, 0.0

    def looks_like(self, keys: list[str], f: np.ndarray | None) -> tuple[str | None, float]:
        """The one plate among ``keys`` whose car ``f`` looks like (for information)."""
        if f is None:
            return None, 0.0
        scores = [(k, s) for k in keys if (s := self.similarity(k, f)) is not None]
        if not scores:
            return None, 0.0
        scores.sort(key=lambda kv: kv[1], reverse=True)
        best, s1 = scores[0]
        s2 = scores[1][1] if len(scores) > 1 else -1.0
        if s1 >= APPEARANCE_MIN and s1 - s2 >= APPEARANCE_MARGIN:
            return best, round(s1, 3)
        return None, 0.0
