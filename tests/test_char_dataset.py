"""Public per-character plate datasets turned into training pairs (tools/train_uae_ocr.py)."""
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import train_uae_ocr as t  # noqa: E402

NAMES = list("0123456789") + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["new_DUBAI", "old_abudabi", "plate"]


def _yolo(c, x1, y1, x2, y2, w=640, h=480):
    return f"{c} {(x1 + x2) / 2 / w:.5f} {(y1 + y2) / 2 / h:.5f} {(x2 - x1) / w:.5f} {(y2 - y1) / h:.5f}"


def _chars(text, x, y, ch=40, cw=24, gap=4):
    out = []
    for i, c in enumerate(text):
        out.append((NAMES.index(c), x + i * (cw + gap), y, x + i * (cw + gap) + cw, y + ch))
    return out


def _dataset(tmp_path):
    root = tmp_path / "ds"
    (root / "data.yaml").parent.mkdir(parents=True)
    (root / "data.yaml").write_text("names: " + str(NAMES) + "\n")
    img = np.full((480, 640, 3), 200, np.uint8)
    samples = {
        # Dubai, one row: code letter left (smaller), then the number; plate box given.
        ("train", "a"): [_yolo(NAMES.index("plate"), 90, 90, 330, 160),
                         _yolo(NAMES.index("new_DUBAI"), 100, 95, 150, 110)]
                        + [_yolo(*b) for b in _chars("K", 110, 115, ch=30, cw=18)]
                        + [_yolo(*b) for b in _chars("31642", 160, 105)],
        # Two-row plate without a plate box: code on top, number below.
        ("train", "b"): [_yolo(*b) for b in _chars("B", 300, 250)]
                        + [_yolo(*b) for b in _chars("61473", 250, 300)],
        # Abu Dhabi: digit code in a box on the left.
        ("valid", "c"): [_yolo(NAMES.index("old_abudabi"), 60, 300, 100, 320)]
                        + [_yolo(*b) for b in _chars("21", 60, 330, ch=28, cw=16)]
                        + [_yolo(*b) for b in _chars("63518", 110, 322)],
        # Not a plate's text (letters after digits): skipped.
        ("train", "d"): [_yolo(*b) for b in _chars("12A", 300, 50)],
    }
    for (split, stem), lines in samples.items():
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(root / split / "images" / f"{stem}.jpg"), img)
        (root / split / "labels" / f"{stem}.txt").write_text("\n".join(lines))
    return root


def test_class_kinds():
    assert t.class_kind("7") == ("char", "7") and t.class_kind("k") == ("char", "K")
    assert t.class_kind("new_DUBAI") == ("emirate", "DXB")
    assert t.class_kind("old_abudabi") == ("emirate", "AUH")
    assert t.class_kind("Ras Al Khaimah") == ("emirate", "RAK")
    assert t.class_kind("License_Plate") == ("plate", "")
    assert t.class_kind("car")[0] == "other"


def test_per_character_dataset(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    rows, stats = t.load_char_dataset(_dataset(tmp_path), work, "chars0")
    got = sorted((text, region, split) for _, text, region, split in rows)
    assert got == [("2163518", "AUH", "val"), ("B61473", "Unknown", "train"),
                   ("K31642", "DXB", "train")]
    assert stats["skipped"] == 1 and stats["plates"] == 3 and stats["with_emirate"] == 2
    for path, *_ in rows:
        assert cv2.imread(str(work / path)) is not None


def test_zip_and_not_per_character(tmp_path):
    root = _dataset(tmp_path)
    zpath = tmp_path / "ds.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        for f in root.rglob("*"):
            zf.write(f, f.relative_to(root))
    work = tmp_path / "work"
    work.mkdir()
    rows, _ = t.load_char_dataset(zpath, work, "z")
    assert len(rows) == 3
    (root / "data.yaml").write_text("names: ['Plate Number', 'Plate Code', 'Dubai']\n")
    rows, stats = t.load_char_dataset(root, work, "y")
    assert rows == [] and "per-character" in stats["error"]
