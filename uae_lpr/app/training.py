"""Your own UAE OCR model: the training set, and trying and switching trained models.

The training set is the plate pictures whose text is known: reads you confirmed or
corrected, full reads of your registered plates, and camera photos you upload and label
in the Training tab. It is downloaded as a zip and trained on a GPU (Google Colab or a
PC, see tools/train_uae_ocr.py); the trained model is uploaded back here, tested against
the current model on pictures it was not trained on, and switched to without a restart.
"""
from __future__ import annotations

import csv
import io
import logging
import re
import secrets
import shutil
import threading
import time
import zipfile
import zlib
from pathlib import Path

import cv2
import numpy as np

from .recognizer import encode_jpeg
from .uae_plates import EMIRATES, UNKNOWN, normalize

log = logging.getLogger(__name__)

MODEL_FILE, CONFIG_FILE = "uae_ocr.onnx", "uae_ocr_plate_config.yaml"
GOOD_SIZE = 300  # samples for a useful model; fewer still train, with more synthetic help
MAX_PENDING = 20  # uploaded photos waiting to be labelled
MAX_PHOTO_PIXELS = 40_000_000


def split_of(code: str, number: str) -> str:
    """'val' for about one plate in seven, else 'train'. By plate, so the same car is never
    in both; fixed, so the add-on tests a trained model on the pictures it never saw."""
    return "val" if zlib.crc32(f"{code}{number}".encode()) % 7 == 0 else "train"


def check_label(emirate: str, code: str, number: str) -> tuple[str, str, str]:
    """A plate typed in the Training tab, cleaned; ValueError when it can't be a UAE plate."""
    emirate = (emirate or UNKNOWN).upper()
    if emirate not in EMIRATES:
        emirate = UNKNOWN
    code, number = normalize(code or ""), normalize(number or "")
    if not re.fullmatch(r"[1-9][0-9]{0,4}", number):
        raise ValueError("The number is 1 to 5 digits and doesn't start with 0")
    if code and not re.fullmatch(r"[A-Z]{1,2}|[1-9][0-9]?", code):
        raise ValueError("The code is one or two letters, or a number from 1 to 99")
    return emirate, code, number


class Training:
    def __init__(self, processor) -> None:
        self.p = processor
        self.storage = processor.storage
        self.model_dir = Path(processor.s.custom_model_dir)
        self.candidate_dir = self.storage.data_dir / "candidate_model"
        self._pending: dict[str, dict] = {}
        self._lock = threading.Lock()
        self.candidate: dict | None = None  # the uploaded model and its test results

    # ------------------------------------------------------------ the set
    def rows(self) -> list[dict]:
        """Every training picture: path, text, emirate, where it came from, split."""
        out = []
        for r in self.storage.training_reads():
            path = self.storage.crop_path(r["id"], "plate")
            if path.exists() and r["number"]:
                out.append({"path": path, "name": f"images/r{r['id']}.jpg", "emirate": r["emirate"] or UNKNOWN,
                            "code": r["code"] or "", "number": r["number"], "source": "read",
                            "raw_ocr": r["raw_text"] or "", "camera": r["camera"] or ""})
        for t in self.storage.training_samples():
            path = self.storage.training_path(t["id"])
            if path.exists():
                out.append({"path": path, "name": f"images/u{t['id']}.jpg", "emirate": t["emirate"] or UNKNOWN,
                            "code": t["code"] or "", "number": t["number"], "source": "upload",
                            "raw_ocr": "", "camera": "upload"})
        for r in out:
            r["split"] = split_of(r["code"], r["number"])
        return out

    def summary(self) -> dict:
        rows = self.rows()
        by_emirate: dict[str, int] = {}
        for r in rows:
            by_emirate[r["emirate"]] = by_emirate.get(r["emirate"], 0) + 1
        uploads = self.storage.training_samples(limit=60)
        return {
            "total": len(rows), "good_size": GOOD_SIZE,
            "from_reads": sum(r["source"] == "read" for r in rows),
            "uploads": sum(r["source"] == "upload" for r in rows),
            "plates": len({(r["code"], r["number"]) for r in rows}),
            "test_pictures": sum(r["split"] == "val" for r in rows),
            "by_emirate": by_emirate,
            "recent_uploads": [{k: t[k] for k in ("id", "emirate", "code", "number", "ts")} for t in uploads],
            "model": self.p.recognizer.model_name if self.p.recognizer else "",
            "custom_active": bool(self.p.recognizer and self.p.recognizer.model_name.startswith("custom")),
            "custom_installed": (self.model_dir / MODEL_FILE).exists(),
            "candidate": self.candidate,
        }

    def dataset_zip(self) -> bytes:
        """The training set in the layout tools/train_uae_ocr.py reads."""
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            ocr_csv, meta_csv = io.StringIO(), io.StringIO()
            ocr_w, meta_w = csv.writer(ocr_csv), csv.writer(meta_csv)
            ocr_w.writerow(["image_path", "plate_text"])
            meta_w.writerow(["image_path", "emirate", "code", "number", "raw_ocr", "source",
                             "camera", "split"])
            for r in self.rows():
                zf.write(r["path"], r["name"])
                ocr_w.writerow([r["name"], f"{r['code']}{r['number']}"])
                meta_w.writerow([r["name"], r["emirate"], r["code"], r["number"], r["raw_ocr"],
                                 r["source"], r["camera"], r["split"]])
            zf.writestr("annotations.csv", ocr_csv.getvalue())
            zf.writestr("metadata.csv", meta_csv.getvalue())
        return buf.getvalue()

    # ------------------------------------------------------ uploaded photos
    def upload(self, data: bytes) -> dict:
        """A camera photo: the plates found in it, each with what the OCR reads, to be
        checked and saved. The photo is kept for a while so a plate the detector missed
        can be boxed by hand."""
        img = _decode(data)
        token = secrets.token_hex(8)
        plates = []
        for raw in self.p.recognizer.recognize(img):
            plates.append(self._plate(raw.plate_bgr, raw.text))
        with self._lock:
            for t in sorted(self._pending, key=lambda t: self._pending[t]["ts"])[:-MAX_PENDING + 1 or None]:
                self._pending.pop(t, None)
            self._pending[token] = {"img": img, "ts": time.time(), "crops": [c.pop("_jpeg") for c in plates]}
        preview = img if img.shape[1] <= 1280 else cv2.resize(img, None, fx=1280 / img.shape[1],
                                                                  fy=1280 / img.shape[1], interpolation=cv2.INTER_AREA)
        return {"token": token, "plates": [dict(c, index=i) for i, c in enumerate(plates)],
                "photo": _data_url(encode_jpeg(preview, 80)), "width": img.shape[1], "height": img.shape[0]}

    def crop(self, token: str, box: list[float]) -> dict:
        """A plate you boxed by hand on an uploaded photo (box in photo pixels)."""
        with self._lock:
            pend = self._pending.get(token)
        if pend is None:
            raise KeyError("This photo has expired: upload it again")
        img = pend["img"]
        x1, y1, x2, y2 = [int(round(float(v))) for v in box]
        x1, x2 = sorted((max(0, x1), min(img.shape[1], x2)))
        y1, y2 = sorted((max(0, y1), min(img.shape[0], y2)))
        if x2 - x1 < 12 or y2 - y1 < 6:
            raise ValueError("Draw a bigger box around the plate")
        reads = self.p.recognizer.recognize(img, (x1, y1, x2, y2), roi_is_plate=True)
        w, h = x2 - x1, y2 - y1
        padded = img[max(0, y1 - h // 5):y2 + h // 5, max(0, x1 - w // 10):x2 + w // 10]
        plate = self._plate(padded, reads[0].text if reads else "")
        with self._lock:
            pend["crops"].append(plate.pop("_jpeg"))
            plate["index"] = len(pend["crops"]) - 1
        return plate

    def _plate(self, crop: np.ndarray, text: str) -> dict:
        jpeg = encode_jpeg(crop, 92)
        guess = {"emirate": UNKNOWN, "code": "", "number": ""}
        fr = self.p.frame_from_text(text, 1.0) if text else None
        if fr and fr.candidates:
            c = fr.candidates[0].plate
            guess = {"emirate": c.emirate if c.emirate in EMIRATES else UNKNOWN, "code": c.code,
                     "number": c.number}
        if guess["emirate"] == UNKNOWN:  # e.g. a letter code: several emirates use them
            guess["emirate"] = self._usual_emirate()
        return {"crop": _data_url(jpeg), "ocr": text, "guess": guess, "_jpeg": jpeg}

    def _usual_emirate(self) -> str:
        default = str(self.p.s.raw.get("default_emirate") or "").upper()
        if default in EMIRATES:
            return default
        rows = self.storage._query("SELECT emirate, COUNT(*) n FROM reads WHERE status IN "
                                   "('confirmed','corrected') AND emirate IN (%s) GROUP BY emirate "
                                   "ORDER BY n DESC LIMIT 1" % ",".join("?" * len(EMIRATES)), tuple(EMIRATES))
        return rows[0]["emirate"] if rows else UNKNOWN

    def save(self, token: str, index: int, emirate: str, code: str, number: str) -> int:
        emirate, code, number = check_label(emirate, code, number)
        with self._lock:
            pend = self._pending.get(token)
            if pend is None or not 0 <= int(index) < len(pend["crops"]):
                raise KeyError("This photo has expired: upload it again")
            jpeg = pend["crops"][int(index)]
        return self.storage.add_training_sample(jpeg, emirate, code, number)

    # -------------------------------------------------------------- models
    def try_model(self, onnx: bytes, config: bytes) -> dict:
        """Load an uploaded model and test it and the current one on the training set's
        test pictures (never trained on). Nothing changes until ``activate``."""
        if not onnx or not config:
            raise ValueError("Choose both files: uae_ocr.onnx and uae_ocr_plate_config.yaml")
        if b"alphabet" not in config or b"max_plate_slots" not in config:
            raise ValueError("The .yaml file isn't a fast-plate-ocr plate config")
        shutil.rmtree(self.candidate_dir, ignore_errors=True)
        self.candidate_dir.mkdir(parents=True)
        (self.candidate_dir / MODEL_FILE).write_bytes(onnx)
        (self.candidate_dir / CONFIG_FILE).write_bytes(config)
        rec = self.p.recognizer
        try:
            new_ocr = rec.load_ocr(self.candidate_dir / MODEL_FILE, self.candidate_dir / CONFIG_FILE)
        except Exception as exc:  # noqa: BLE001
            shutil.rmtree(self.candidate_dir, ignore_errors=True)
            raise ValueError(f"The model doesn't load: {str(exc).splitlines()[0][:200]}") from exc
        rows = self.rows()
        test = [r for r in rows if r["split"] == "val"] or rows
        result = {"uploaded": time.time(), "size_mb": round(len(onnx) / 1e6, 1),
                  "pictures": len(test), "held_out": any(r["split"] == "val" for r in rows),
                  "current": self._score(None, test), "new": self._score(new_ocr, test)}
        self.candidate = result
        log.info("Trained model tested on %d pictures: current %d%%, new %d%%", len(test),
                 result["current"]["plate_pct"], result["new"]["plate_pct"])
        return result

    def _score(self, ocr, rows: list[dict]) -> dict:
        right = emirate_right = with_region = 0
        misses = []
        for r in rows:
            img = cv2.imread(str(r["path"]))
            if img is None:
                continue
            reads = self.p.recognizer.read_with(ocr, img)
            text = normalize(reads[0].text) if reads else ""
            want = f"{r['code']}{r['number']}"
            if text == want:
                right += 1
            elif len(misses) < 8:
                misses.append({"want": want, "got": text or "—"})
            # Only a UAE model's region is an emirate (the built-in one names countries).
            if reads and reads[0].region in EMIRATES and r["emirate"] in EMIRATES:
                with_region += 1
                emirate_right += reads[0].region == r["emirate"]
        n = max(1, len(rows))
        return {"plate_pct": round(100 * right / n), "right": right, "total": len(rows),
                "emirate_pct": round(100 * emirate_right / with_region) if with_region else None,
                "misses": misses}

    def activate(self) -> str:
        """Switch to the tested model now, and on every start from here on."""
        if not (self.candidate_dir / MODEL_FILE).exists():
            raise ValueError("Upload a trained model first")
        self.model_dir.mkdir(parents=True, exist_ok=True)
        for f in (MODEL_FILE, CONFIG_FILE):
            shutil.copy(self.candidate_dir / f, self.model_dir / f)
        name = self.p.recognizer.use_ocr(self.model_dir / MODEL_FILE, self.model_dir / CONFIG_FILE)
        self.storage.set_setting("ocr", "custom")
        self.candidate = None
        shutil.rmtree(self.candidate_dir, ignore_errors=True)
        log.info("Now reading plates with your trained model (%s)", name)
        return name

    def use_builtin(self) -> str:
        name = self.p.recognizer.use_builtin()
        self.storage.set_setting("ocr", "builtin")
        log.info("Back to the built-in OCR model (%s)", name)
        return name


def _decode(data: bytes) -> np.ndarray:
    try:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        img = None
    if img is None:
        raise ValueError("Not an image (or larger than 40 megapixels)")
    if img.shape[0] * img.shape[1] > MAX_PHOTO_PIXELS:
        raise ValueError("Image too large")
    return img


def _data_url(jpeg: bytes) -> str:
    import base64
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
