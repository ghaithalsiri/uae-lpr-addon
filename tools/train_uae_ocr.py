#!/usr/bin/env python3
"""Train a UAE-specific plate OCR model from the add-on's verified reads.

Run this on a PC (a GPU helps but is not required), not on the Home Assistant box:

    pip install "fast-plate-ocr[train,onnx]==1.1.0"
    python train_uae_ocr.py uae_lpr_dataset.zip --out uae_model --synthetic 20000

Then upload ``uae_model/uae_ocr.onnx`` and ``uae_model/uae_ocr_plate_config.yaml`` in the
add-on's Training tab: it tests the model against the current one and switches to it.
On Google Colab use notebooks/train_uae_ocr.ipynb instead (free GPU, nothing to install).

The model learns two things at once:
* the characters (category code + number), and
* the emirate, as the model's "region" output - so the add-on gets an emirate
  prediction straight from the OCR, on top of its own visual classifier.

``--synthetic`` renders extra UAE-layout plates (letter codes, Abu Dhabi
style coloured code boxes, two-row square plates). They teach the character
layout but are labelled emirate "Unknown" because their styling is only
approximate; the emirate head is trained on your real, verified crops only.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import os
import random
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

EMIRATES = ["DXB", "AUH", "SHJ", "AJM", "UAQ", "RAK", "FUJ"]
ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"

PLATE_CONFIG = f"""\
max_plate_slots: 10
alphabet: '{ALPHABET}'
pad_char: '_'
img_height: 64
img_width: 128
keep_aspect_ratio: false
interpolation: linear
image_color_mode: rgb
plate_regions: {EMIRATES + ['Unknown']}
"""

# Compact Convolutional Transformer, close to the hub's "cct-s" size.
MODEL_CONFIG = """\
model: cct
rescaling:
  scale: 0.00392156862745098
  offset: 0.0
tokenizer:
  blocks:
    - { layer: Conv2D, filters: 32, kernel_size: 3, strides: 1 }
    - { layer: BatchNormalization }
    - { layer: MaxBlurPooling2D, pool_size: 2, filter_size: 3 }
    - { layer: Conv2D, filters: 64, kernel_size: 3, strides: 1 }
    - { layer: BatchNormalization }
    - { layer: MaxBlurPooling2D, pool_size: 2, filter_size: 3 }
    - { layer: Conv2D, filters: 96, kernel_size: 3, strides: 1 }
    - { layer: BatchNormalization }
    - { layer: MaxBlurPooling2D, pool_size: 2, filter_size: 3 }
    - { layer: Conv2D, filters: 128, kernel_size: 3, strides: 1 }
    - { layer: BatchNormalization }
  patch_size: 1
  positional_emb: true
transformer_encoder:
  layers: 4
  heads: 2
  projection_dim: 128
  units: [256, 128]
  activation: relu  # exact GELU does not export to ONNX via tf2onnx
  stochastic_depth: 0.1
  attention_dropout: 0.1
  mlp_dropout: 0.1
  head_mlp_dropout: 0.2
  token_reducer_heads: 2
"""

FONTS = [cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_TRIPLEX]


# --------------------------------------------------------------- synthetic
def _rand_plate_text(rng: random.Random) -> tuple[str, str, str]:
    """Returns (style, code, number)."""
    style = rng.choice(["dubai_panel", "dubai_panel", "dubai_panel", "letter", "two_letter",
                        "num_box", "num_band", "square"])
    number = str(rng.randint(1, 99999 if rng.random() < 0.8 else 9999))
    if style == "two_letter":
        code = "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(2))
    elif style in ("num_box", "num_band"):
        code = str(rng.randint(1, 50 if style == "num_box" else 4))
    elif style == "dubai_panel" and rng.random() < 0.25:
        code = "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(2))
    else:
        code = rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    return style, code, number


def _render(style: str, code: str, number: str, rng: random.Random) -> np.ndarray:
    ink = tuple(rng.randint(0, 40) for _ in range(3))
    paper = tuple(rng.randint(215, 255) for _ in range(3))
    font = rng.choice(FONTS)
    thick = rng.randint(4, 7)
    if style == "square":
        img = np.full((220, 260, 3), paper, np.uint8)
        cv2.putText(img, code, (20, 90), font, 2.6, ink, thick)
        cv2.putText(img, "UAE" if rng.random() < 0.5 else "", (150, 80), font, 1.0, ink, 2)
        cv2.putText(img, number, (15, 190), font, 2.6 if len(number) < 5 else 2.0, ink, thick)
    else:
        img = np.full((110, 520, 3), paper, np.uint8)
        x = 25
        if style == "num_box":
            box = (rng.randint(20, 60), rng.randint(20, 60), rng.randint(170, 230))
            cv2.rectangle(img, (6, 6), (110, 103), box, -1)
            cv2.putText(img, code, (18 if len(code) == 2 else 38, 85), font, 2.2, (255, 255, 255), thick)
            x = 165
        elif style == "dubai_panel":
            # Current Dubai design: small emirate logo text on top of a left panel,
            # the code letter(s) underneath, the big number on the right.
            cv2.putText(img, rng.choice(["DUBAI", "DUBAI", "DXB"]), (14, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.7, 1.0), ink, 2)
            cv2.putText(img, code, (26, 96), font, rng.uniform(1.2, 1.6), ink, thick - 1)
            if rng.random() < 0.6:
                cv2.line(img, (125, 10), (125, 100), ink, 2)
            x = 150
        elif style == "num_band":
            band = (rng.randint(0, 40), rng.randint(100, 150), rng.randint(220, 255))
            cv2.rectangle(img, (4, 4), (515, 26), band, -1)
            cv2.putText(img, code, (30, 95), font, 2.2, ink, thick)
            x = 150
        else:
            cv2.putText(img, code, (x, 90), font, 2.4, ink, thick)
            x += 80 * len(code) + rng.randint(30, 90)
        cv2.putText(img, number, (x, 92), font, 2.4, ink, thick)
    cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), ink, rng.randint(2, 5))
    return _augment(img, rng)


def _augment(img: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = img.shape[:2]
    d = 0.08
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[rng.uniform(-d, d) * w + px, rng.uniform(-d, d) * h + py] for px, py in src])
    img = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h),
                              borderMode=cv2.BORDER_REPLICATE)
    scale = rng.uniform(0.15, 0.6)  # simulate distance / low resolution
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.5:
        k = rng.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)
    img = img.astype(np.float32) * rng.uniform(0.5, 1.3) + rng.uniform(-40, 30)
    img += np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, rng.uniform(2, 12), img.shape)
    if rng.random() < 0.3:  # night IR look
        img = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ data
def load_real(dataset: Path, work: Path) -> list[tuple[str, str, str, str]]:
    """Returns (image_path relative to work, plate_text, region, split)."""
    if dataset.suffix == ".zip":
        with zipfile.ZipFile(dataset) as zf:
            zf.extractall(work / "real")
        root = work / "real"
    else:
        root = dataset
    rows = []
    with open(root / "metadata.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            text = f"{r['code'] or ''}{r['number']}".upper()
            if not text or len(text) > 10:
                continue
            region = r["emirate"] if r["emirate"] in EMIRATES else "Unknown"
            src = root / r["image_path"]
            if src.exists():
                rel = src.relative_to(work) if src.is_relative_to(work) else src
                # The add-on picks the test plates ("val"): it tests the trained model on
                # them, so they must never be trained on.
                rows.append((str(rel), text, region, r.get("split") or ""))
    return rows


def write_csv(path: Path, rows: list[tuple[str, str, str]]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_path", "plate_text", "plate_region"])
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path, help="uae_lpr_dataset.zip from the add-on (Training tab)")
    ap.add_argument("--out", type=Path, default=Path("uae_model"))
    ap.add_argument("--synthetic", type=int, default=20000, help="synthetic plates to add (0 = none)")
    ap.add_argument("--real-repeat", type=int, default=5,
                    help="oversample real crops this many times (they are scarce but matter most)")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    work = args.out / "work"
    if work.exists():
        shutil.rmtree(work)
    (work / "synthetic").mkdir(parents=True)

    real = load_real(args.dataset.resolve(), work.resolve())
    print(f"Real verified crops: {len(real)}")
    if any(split for *_, split in real):
        val_plates = {t for _, t, _, split in real if split == "val"}
    else:  # a dataset from before 0.6.0: split by plate here
        plates = sorted({t for _, t, _, _ in real})
        rng.shuffle(plates)
        val_plates = set(plates[: max(1, len(plates) // 7)]) if len(plates) > 7 else set()
    # By plate, so the same car is never in both training and validation.
    train = [r[:3] for r in real if r[1] not in val_plates] * args.real_repeat
    val = [r[:3] for r in real if r[1] in val_plates]
    print(f"Real plates kept for testing: {len(val_plates)} ({len(val)} pictures)")

    synth = []
    for i in range(args.synthetic):
        style, code, number = _rand_plate_text(rng)
        name = f"synthetic/{i:06d}.jpg"
        cv2.imwrite(str(work / name), _render(style, code, number, rng))
        synth.append((name, code + number, "Unknown"))
    n_val_synth = max(len(synth) // 20, 0)
    val += synth[:n_val_synth]
    train += synth[n_val_synth:]
    if not train or not val:
        print("Not enough data: verify more reads in the add-on or use --synthetic.")
        return 1
    rng.shuffle(train)
    write_csv(work / "train.csv", train)
    write_csv(work / "val.csv", val)
    (work / "plate_config.yaml").write_text(PLATE_CONFIG)
    (work / "model_config.yaml").write_text(MODEL_CONFIG)
    print(f"Train rows: {len(train)}  Validation rows: {len(val)}")

    exe = shutil.which("fast-plate-ocr") or str(Path(sys.executable).parent / "fast-plate-ocr")
    if not Path(exe).exists():
        print("fast-plate-ocr CLI not found: pip install 'fast-plate-ocr[train,onnx]==1.1.0'")
        return 1
    cli = [exe]
    subprocess.run(cli + [
        "train",
        "--model-config-file", str(work / "model_config.yaml"),
        "--plate-config-file", str(work / "plate_config.yaml"),
        "--annotations", str(work / "train.csv"),
        "--val-annotations", str(work / "val.csv"),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--output-dir", str(work / "trained"),
        "--early-stopping-patience", "25",
        "--seed", str(args.seed),
    ], check=True)

    ckpts = sorted((work / "trained").rglob("*.keras"), key=lambda p: p.stat().st_mtime)
    if not ckpts:
        print("Training produced no checkpoint")
        return 1
    # Prefer the best-validation checkpoint over the last epoch.
    best = next((p for p in reversed(ckpts) if p.name != "last.keras"), ckpts[-1])
    print(f"Exporting {best}")
    env = dict(os.environ)
    if importlib.util.find_spec("tensorflow") is not None:
        env["KERAS_BACKEND"] = "tensorflow"  # most reliable ONNX export path
    subprocess.run(cli + [
        "export", "--model", str(best), "--format", "onnx",
        "--plate-config-file", str(work / "plate_config.yaml"),
        "--save-dir", str(args.out),
    ], check=True, env=env)
    onnx = sorted(args.out.glob("*.onnx"), key=lambda p: p.stat().st_mtime)[-1]
    onnx.rename(args.out / "uae_ocr.onnx")
    shutil.copy(work / "plate_config.yaml", args.out / "uae_ocr_plate_config.yaml")
    print(f"\nDone. Upload these two files in the add-on's Training tab (Try a trained model):\n"
          f"  {args.out / 'uae_ocr.onnx'}\n  {args.out / 'uae_ocr_plate_config.yaml'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
