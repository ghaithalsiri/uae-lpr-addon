"""Import a public UAE plate dataset exported from Roboflow (YOLO format) into the training set.

Such datasets mark *where* the parts of a plate are (the emirate, the code and the number:
e.g. https://universe.roboflow.com/uaeplates/uae-car-plates, CC BY 4.0), not what they say.
The text is read here, with each part read on its own: the code cut out and put beside the
number is read far better than the small code on the whole plate. A plate whose reads
agree is added to the training set; the others wait in the Training tab to be checked.
"""
from __future__ import annotations

import logging
import re
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import PurePosixPath

import cv2
import numpy as np

from .uae_plates import UNKNOWN, normalize

log = logging.getLogger(__name__)

# Roboflow class names (any spelling) -> emirate.
_EMIRATE_NAMES = {
    "abudhabi": "AUH", "auh": "AUH", "dubai": "DXB", "dxb": "DXB", "sharjah": "SHJ", "shj": "SHJ",
    "ajman": "AJM", "ajm": "AJM", "ummalquwain": "UAQ", "ummalqaiwain": "UAQ", "uaq": "UAQ",
    "rasalkhaimah": "RAK", "raselkhaima": "RAK", "raselkhaimah": "RAK", "rasalkhaima": "RAK",
    "rak": "RAK", "fujairah": "FUJ", "fujeirah": "FUJ", "fuj": "FUJ",
}
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
MAX_IMAGES = 20000


def class_role(name: str) -> str | None:
    """'code', 'number', an emirate ('DXB', ...), or None for a class we don't use."""
    key = re.sub(r"[^a-z]", "", name.lower())
    if key in _EMIRATE_NAMES:
        return _EMIRATE_NAMES[key]
    if "code" in key:
        return "code"
    if "number" in key or key in ("num", "digits"):
        return "number"
    return None


def read_names(text: str) -> list[str]:
    """The class names of a data.yaml (a list, or a {id: name} mapping)."""
    import yaml
    data = yaml.safe_load(text) or {}
    names = data.get("names") or []
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]
    return [str(n) for n in names]


def source_key(path: str) -> str:
    """Roboflow saves each augmented copy as <name>_jpg.rf.<hash>.jpg: one key per photo."""
    name = PurePosixPath(path).name
    return name.split(".rf.")[0] if ".rf." in name else name.rsplit(".", 1)[0]


@dataclass
class Box:
    role: str
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2


@dataclass
class PlateParts:
    number: Box
    code: Box | None = None
    emirate: str = UNKNOWN
    extra: list[Box] = field(default_factory=list)  # the emirate box, for the plate's extent

    def plate_box(self) -> tuple[float, float, float, float]:
        boxes = [self.number] + ([self.code] if self.code else []) + self.extra
        return (min(b.x1 for b in boxes), min(b.y1 for b in boxes),
                max(b.x2 for b in boxes), max(b.y2 for b in boxes))


def parse_labels(text: str, roles: list[str | None], w: int, h: int) -> list[Box]:
    """YOLO lines (class cx cy bw bh, 0-1) to boxes in pixels; polygons use their extent."""
    out = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cls, vals = int(float(parts[0])), [float(v) for v in parts[1:]]
        except ValueError:
            continue
        role = roles[cls] if 0 <= cls < len(roles) else None
        if role is None:
            continue
        if len(vals) == 4:
            cx, cy, bw, bh = vals
            x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
        else:  # segmentation polygon: x y x y ...
            xs, ys = vals[0::2], vals[1::2]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        out.append(Box(role, max(0.0, x1) * w, max(0.0, y1) * h, min(1.0, x2) * w, min(1.0, y2) * h))
    return out


def group_plates(boxes: list[Box]) -> list[PlateParts]:
    """One plate per number box, with the code and emirate boxes nearest to it (a photo
    can show several cars)."""
    numbers = [b for b in boxes if b.role == "number"]
    codes = [b for b in boxes if b.role == "code"]
    emirates = [b for b in boxes if b.role not in ("code", "number")]
    plates = []
    for n in numbers:
        nh, nw = n.y2 - n.y1, n.x2 - n.x1
        reach = max(nh * 4, nw * 1.2)

        def near(b: Box) -> float:
            return ((b.cx - n.cx) ** 2 + (b.cy - n.cy) ** 2) ** 0.5

        p = PlateParts(n)
        cands = [b for b in codes if near(b) < reach]
        if cands:
            p.code = min(cands, key=near)
        cands = [b for b in emirates if near(b) < reach * 1.5]
        if cands:
            e = min(cands, key=near)
            p.emirate, p.extra = e.role, [e]
        plates.append(p)
    return plates


def _cut(img: np.ndarray, box, pad_x: float, pad_y: float) -> np.ndarray:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    x1, x2 = int(max(0, x1 - w * pad_x)), int(min(img.shape[1], x2 + w * pad_x))
    y1, y2 = int(max(0, y1 - h * pad_y)), int(min(img.shape[0], y2 + h * pad_y))
    return img[y1:y2, x1:x2]


def _height(img: np.ndarray, h: int) -> np.ndarray:
    return cv2.resize(img, (max(1, round(img.shape[1] * h / img.shape[0])), h),
                      interpolation=cv2.INTER_CUBIC)


def composite(code: np.ndarray, number: np.ndarray) -> np.ndarray:
    """The code, enlarged to the number's height, then the number: read as one line."""
    h = max(48, number.shape[0])
    num = _height(number, h)
    cd = _height(code, h)
    gap = np.full((h, max(4, h // 6), 3), int(np.median(num)), np.uint8)
    return np.hstack([cd, gap, num])


_PLATE = re.compile(r"([A-Z]{1,2}|[1-9][0-9]?)?([1-9][0-9]{0,4})")
_CODED = re.compile(r"([A-Z]{1,2})([1-9][0-9]{0,4})")
MIN_CHAR_CONF = 0.2  # a read with a character below this is a guess: not a vote
WIDTHS = (1.0, 1.5, 2.0)  # the photos were stretched to 640x640: try the plate wider


def read_plate(read, img: np.ndarray, p: PlateParts) -> dict:
    """Read one plate's text. ``read(crop)`` returns (text, lowest char confidence) or None.

    Roboflow stretched each photo to a square, squeezing the characters by an unknown
    amount, so the plate is read at several widths, and each time three ways: the number
    alone, the code and number together, and the code enlarged beside the number. The
    answer most reads give wins; it is trusted ("sure") only when it is a clear majority,
    the number comes from at least two of the ways, and the code from three reads."""
    x1, y1, x2, y2 = p.plate_box()
    w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)
    ox, oy = int(max(0, x1 - w * 0.4)), int(max(0, y1 - h * 0.6))
    region = img[oy:int(min(img.shape[0], y2 + h * 0.6)), ox:int(min(img.shape[1], x2 + w * 0.4))]
    if region.size == 0:
        return {"code": "", "number": "", "emirate": p.emirate, "sure": False, "ocr": ""}
    nums: Counter = Counter()
    codes: Counter = Counter()
    ways: dict[str, set] = {}
    notes = []

    def vote(number: str, way: str, code: str | None = None) -> None:
        nums[number] += 1
        ways.setdefault(number, set()).add(way)
        if code:
            codes[code] += 1

    def text(crop) -> str:
        r = read(crop)
        t = normalize(r[0]) if r and r[1] >= MIN_CHAR_CONF else ""
        notes.append(t or "?")
        return t

    for wide in WIDTHS:
        up = max(1.0, 64 / h)  # small plates: enlarge
        im = cv2.resize(region, None, fx=wide * up, fy=up, interpolation=cv2.INTER_CUBIC)

        def at(b: Box) -> tuple[float, float, float, float]:
            return ((b.x1 - ox) * wide * up, (b.y1 - oy) * up, (b.x2 - ox) * wide * up, (b.y2 - oy) * up)

        nb = at(p.number)
        num_crop = _cut(im, nb, 0.12, 0.3)
        t = text(num_crop)
        if re.fullmatch(r"[1-9][0-9]{0,4}", t):
            vote(t, "number")
        both = nb
        if p.code is not None:
            cb = at(p.code)
            both = (min(nb[0], cb[0]), min(nb[1], cb[1]), max(nb[2], cb[2]), max(nb[3], cb[3]))
        m = _PLATE.fullmatch(text(_cut(im, both, 0.1, 0.25)))
        if m:
            vote(m.group(2), "plate", m.group(1) if p.code is not None else None)
        if p.code is not None:
            for pad in (0.1, 0.35):
                m = _CODED.fullmatch(text(composite(_cut(im, at(p.code), pad, pad), num_crop)))
                if m:
                    vote(m.group(2), "beside", m.group(1))

    def top(c: Counter) -> tuple[str, int, int]:
        best = c.most_common(2)
        if not best:
            return "", 0, 0
        return best[0][0], best[0][1], best[1][1] if len(best) > 1 else 0

    number, n, n2 = top(nums)
    code, c, c2 = top(codes) if p.code is not None else ("", 0, 0)
    sure = (len(ways.get(number, ())) >= 2 and n >= 4 and n >= 2 * n2
            and (p.code is None or (c >= 3 and c >= 2 * c2)))
    return {"code": code, "number": number, "emirate": p.emirate, "sure": bool(number) and sure,
            "ocr": " ".join(notes)}


def plate_crop(img: np.ndarray, p: PlateParts) -> np.ndarray:
    """The whole plate, padded like the add-on's own crops."""
    return _cut(img, p.plate_box(), 0.1, 0.2)


def scan_zip(zf: zipfile.ZipFile) -> tuple[list[str | None], list[tuple[str, str]]]:
    """The class roles and the (image, label file) pairs of a Roboflow YOLO export."""
    names = [n for n in zf.namelist() if PurePosixPath(n).name == "data.yaml"]
    if not names:
        raise ValueError("No data.yaml in the zip: export the dataset from Roboflow in YOLOv8 format")
    roles = [class_role(n) for n in read_names(zf.read(names[0]).decode("utf-8", "replace"))]
    if "number" not in roles:
        raise ValueError("The dataset has no plate number class (e.g. 'Plate Number'): its boxes "
                         "mark only whole plates, so the plate text can't be read from it")
    files = set(zf.namelist())
    pairs = []
    for n in sorted(files):
        path = PurePosixPath(n)
        if path.suffix.lower() not in IMAGE_EXT or "images" not in path.parts:
            continue
        parts = list(path.parts)
        parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
        label = str(PurePosixPath(*parts).with_suffix(".txt"))
        if label in files:
            pairs.append((n, label))
    if not pairs:
        raise ValueError("No images with labels found in the zip")
    return roles, pairs[:MAX_IMAGES]
