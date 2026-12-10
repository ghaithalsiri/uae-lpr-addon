"""Helping the generic OCR with UAE plate layouts it doesn't know.

Dubai (and similar) one-row plates print the code as a small letter under the
emirate name, left of the number. Generic plate OCR models were trained on plates
where everything is the same size, so they read the number and skip the letter, more so
when the plate is seen at an angle. Here the plate is straightened, the small code
glyph is found left of the number, enlarged to the number's height, and the two are
put side by side so the OCR reads them as one ordinary plate.
"""
from __future__ import annotations

import cv2
import numpy as np


def _order(pts: np.ndarray) -> np.ndarray:
    s = pts.sum(1)
    d = np.diff(pts, axis=1).ravel()
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]])


def binarize(img: np.ndarray) -> np.ndarray:
    """Dark text on a light background, 0/255."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return 255 - bw if bw.mean() < 128 else bw


def rectify(crop: np.ndarray, min_width: int = 240) -> np.ndarray | None:
    """The plate's light rectangle warped flat (undoing tilt and perspective), or None
    when no plate-shaped light area is found."""
    if crop is None or crop.size == 0 or min(crop.shape[:2]) < 12:
        return None
    gray = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bw)
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[i, cv2.CC_STAT_AREA] < 0.15 * bw.size:
        return None
    contours, _ = cv2.findContours((labels == i).astype(np.uint8) * 255,
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    quad = None
    for eps in np.linspace(0.01, 0.1, 19):
        approx = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
        if len(approx) == 4:
            quad = approx.reshape(4, 2).astype(np.float32)
            break
    if quad is None:
        quad = cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)
    q = _order(quad)
    w = max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))
    h = max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))
    if h < 4 or not 1.8 <= w / h <= 7:  # not a one-row plate
        return None
    W = int(max(w, min_width))
    H = int(round(W * h / w))
    m = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
    return cv2.warpPerspective(crop, m, (W, H), flags=cv2.INTER_CUBIC)


def find_code(plate: np.ndarray) -> dict | None:
    """Boxes of the number and of the small code glyph left of it, on a straightened
    one-row plate; None when there is no such glyph."""
    H, W = plate.shape[:2]
    ink = 255 - binarize(plate)
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    comps = [stats[i] for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 6]
    tall = [c for c in comps if 0.4 * H < c[3] < 0.95 * H and c[2] < 0.3 * W]
    if len(tall) < 3:
        return None
    top = sorted(int(c[3]) for c in tall)[-3]
    digits = [c for c in tall if c[3] >= 0.8 * top]
    if len(digits) < 3:
        return None
    dx = min(int(c[0]) for c in digits)
    dy1 = min(int(c[1]) for c in digits)
    dy2 = max(int(c[1] + c[3]) for c in digits)
    # The code: smaller than the digits, in the lower part, left of the number, not a
    # thin line or the plate's edge.
    code = [c for c in comps if c[0] + c[2] < dx - 1 and 0.25 * top < c[3] < 0.75 * top
            and c[1] + c[3] / 2 > 0.5 * H and c[0] > 0.01 * W and 0.25 * c[3] < c[2] < 1.6 * c[3]]
    if not code or len(code) > 2:
        return None
    x1 = min(int(c[0]) for c in code)
    y1 = min(int(c[1]) for c in code)
    x2 = max(int(c[0] + c[2]) for c in code)
    y2 = max(int(c[1] + c[3]) for c in code)
    return {"code": (x1, y1, x2, y2), "number": (dx, dy1, W, dy2)}


def code_composites(plate: np.ndarray) -> list[np.ndarray]:
    """Plate-like pictures with the code enlarged beside the number, in a few styles
    (the OCR's answers are compared, see ``Recognizer``). Empty when no code glyph."""
    found = find_code(plate)
    if not found:
        return []
    gray = cv2.createCLAHE(2.0, (4, 4)).apply(cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY))
    bw = binarize(plate)
    if gray[bw > 0].mean() < gray[bw == 0].mean():  # light text on dark: flip
        gray = 255 - gray
    bg = int(np.percentile(gray, 80))
    x1, y1, x2, y2 = found["code"]
    nx1, ny1, nx2, ny2 = found["number"]
    p = max(2, (y2 - y1) // 5)
    q = max(2, (ny2 - ny1) // 8)
    num = gray[max(0, ny1 - q):ny2 + q, max(0, nx1 - q):nx2]
    out = []
    for source, scale, gap in ((bw, 0.8, 0.3), (bw, 0.6, 0.3), (gray, 0.8, 0.3)):
        code = source[max(0, y1 - p):y2 + p, max(0, x1 - p):x2 + p]
        if code.size == 0 or num.size == 0:
            continue
        code = np.where(code > 127, bg, 0).astype(np.uint8) if source is bw else code
        s = scale * num.shape[0] / code.shape[0]
        code = cv2.resize(code, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)[: num.shape[0]]
        above = np.full((num.shape[0] - code.shape[0], code.shape[1]), bg, np.uint8)
        row = np.hstack([np.full((num.shape[0], num.shape[0] // 4), bg, np.uint8),
                         np.vstack([above, code]),
                         np.full((num.shape[0], max(1, int(gap * num.shape[0]))), bg, np.uint8),
                         num])
        row = cv2.copyMakeBorder(row, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=bg)
        out.append(cv2.cvtColor(row, cv2.COLOR_GRAY2BGR))
    return out


def near(a: str, b: str) -> bool:
    """``a`` and ``b`` differ by at most one inserted, missing or changed character."""
    if abs(len(a) - len(b)) > 1:
        return False
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] <= 1
