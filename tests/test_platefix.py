"""Reading the small code letter of Dubai-style plates (app.platefix + Recognizer)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "uae_lpr"))

from app.platefix import code_composites, find_code, near, rectify  # noqa: E402


def dubai_plate(code="K", number="31642"):
    """A one-row plate like Dubai's: DUBAI and a small code on the left, a big number."""
    img = np.full((110, 520, 3), 245, np.uint8)
    cv2.putText(img, "DUBAI", (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2)
    if code:
        cv2.putText(img, code, (45, 92), cv2.FONT_HERSHEY_DUPLEX, 1.4, (10, 10, 10), 3)
    cv2.putText(img, number, (190, 95), cv2.FONT_HERSHEY_DUPLEX, 2.6, (10, 10, 10), 6)
    return img


def on_car(plate, angle=0.0):
    """The plate on a dark bumper, tilted by ``angle`` degrees."""
    scene = np.full((400, 700, 3), 40, np.uint8)
    scene[145:255, 90:610] = plate
    m = cv2.getRotationMatrix2D((350, 200), angle, 1.0)
    return cv2.warpAffine(scene, m, (700, 400), borderValue=(40, 40, 40))[40:360, 50:650]


@pytest.mark.parametrize("angle", [0, 15, -20])
def test_rectify_straightens_a_tilted_plate(angle):
    flat = rectify(on_car(dubai_plate(), angle))
    assert flat is not None
    h, w = flat.shape[:2]
    assert 4.0 < w / h < 5.5  # the plate's own shape, 520 x 110


@pytest.mark.parametrize("angle", [0, 15, -20])
def test_small_code_found_left_of_the_number(angle):
    found = find_code(rectify(on_car(dubai_plate(), angle)))
    assert found is not None
    x1, y1, x2, y2 = found["code"]
    assert x2 < found["number"][0]  # left of the number
    assert len(code_composites(rectify(on_car(dubai_plate(), angle)))) == 3


def test_no_code_no_composite():
    assert find_code(rectify(on_car(dubai_plate(code="")))) is None
    assert code_composites(rectify(on_car(dubai_plate(code="")))) == []
    assert rectify(np.zeros((5, 5, 3), np.uint8)) is None


def test_near():
    assert near("31642", "31642") and near("3164", "31642") and near("31641", "31642")
    assert not near("316", "31642") and not near("12345", "31642")


class _Res:
    def __init__(self, text, conf):
        self.text, self.confidence = text, [conf] * len(text)
        self.region, self.region_confidence = None, 0.0


class _OCR:
    """Main read: the number only; composites: whatever ``answers`` says, in turn."""
    def __init__(self, answers):
        self.answers = list(answers)

    def predict(self, img):
        if img.shape[1] > 2.5 * img.shape[0] and self.answers and getattr(self, "main_done", False):
            return self.answers.pop(0)
        self.main_done = True
        return _Res("31642", 0.99)


def _recognizer(answers):
    from app.recognizer import Recognizer
    r = Recognizer.__new__(Recognizer)
    r._last_number = ""
    r.alpr = type("A", (), {"ocr": _OCR(answers)})()
    return r


@pytest.mark.parametrize("answers, code", [
    ([_Res("K31642", 0.97)] * 3, "K"),                                         # all agree
    ([_Res("K3164", 0.95), _Res("31642", 0.99), _Res("K31642", 0.9)], "K"),     # one misses it
    ([_Res("K31642", 0.97), _Res("X31642", 0.9), _Res("K31642", 0.9)], None),   # disagree
    ([_Res("K31642", 0.5)] * 3, None),                                         # not sure
    ([_Res("C12345", 0.99)] * 3, None),                                        # another number
])
def test_small_code_accepted_only_when_sure(answers, code):
    r = _recognizer(answers)
    text = r._ocr(on_car(dubai_plate(), 10))[0]
    assert text == (f"{code} 31642" if code else "31642")


# ---------------------------------------------- the number code in a coloured box
def boxed_plate(code="21", number="63518", box_bgr=(40, 40, 200)):
    """An Abu Dhabi-style plate: the code white in a coloured box, the number black."""
    img = np.full((110, 520, 3), 245, np.uint8)
    cv2.rectangle(img, (0, 0), (519, 109), (20, 20, 20), 3)
    cv2.rectangle(img, (8, 8), (118, 101), box_bgr, -1)
    cv2.putText(img, code, (20, 82), cv2.FONT_HERSHEY_DUPLEX, 2.0, (255, 255, 255), 5)
    cv2.putText(img, "U.A.E", (135, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1)
    cv2.putText(img, number, (215, 88), cv2.FONT_HERSHEY_DUPLEX, 2.3, (10, 10, 10), 6)
    return img


class _BoxOCR:
    """The plate read as ``main``; the code box beside the number read as ``box``."""
    def __init__(self, main, box):
        self.main, self.box, self.calls = main, box, 0

    def predict(self, img):
        self.calls += 1
        if self.calls == 1:
            return _Res(self.main, 0.95)
        return _Res(self.box, 0.9) if self.box else None


def _box_recognizer(main, box):
    r = _recognizer([])
    r.alpr.ocr = _BoxOCR(main, box)
    r._read_small_code = lambda *a: None
    r._reread_code_box = lambda *a: None
    return r


@pytest.mark.parametrize("main, box, want", [
    ("1763518", "2163518", "21 63518"),   # a model misread the white-on-red code
    ("17 63518", "2163518", "21 63518"),
    ("223518", "2163518", "21 63518"),    # the code ran into the number: one digit off
    ("63518", "2163518", "21 63518"),     # the code not read at all
    ("21 63518", "2163518", "21 63518"),  # already right
    ("63518", "63518", "63518"),          # the box added nothing
    ("63518", "2154329", "63518"),        # another number: not this plate's box
])
def test_code_in_a_red_box_read_on_its_own(main, box, want):
    r = _box_recognizer(main, box)
    assert r._ocr(boxed_plate())[0] == want


def test_a_blue_logo_is_not_a_code_box():
    # e.g. Dubai's coloured logo on the left: never read as a number code
    r = _box_recognizer("63518", "2163518")
    assert r._ocr(boxed_plate(box_bgr=(200, 120, 30)))[0] == "63518"
    assert r.alpr.ocr.calls == 1
