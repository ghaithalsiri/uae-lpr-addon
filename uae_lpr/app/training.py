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
import json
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

from . import roboflow
from .recognizer import encode_jpeg
from .uae_plates import EMIRATES, UNKNOWN, normalize

log = logging.getLogger(__name__)

MODEL_FILE, CONFIG_FILE = "uae_ocr.onnx", "uae_ocr_plate_config.yaml"
RESULT_FILE = "test_result.json"
GOOD_SIZE = 300  # samples for a useful model; fewer still train, with more synthetic help
MAX_PENDING = 20  # uploaded photos waiting to be labelled
MAX_PHOTO_PIXELS = 40_000_000
CHECK = "roboflow-check"  # an imported plate whose text wasn't sure: checked in the Training tab
TRAINED_SOURCES = ("upload", "roboflow")
LIKELIEST = ("DXB", "AUH", "SHJ", "AJM", "RAK", "UAQ", "FUJ")  # most plates first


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
        self.model_dir = Path(processor.s.trained_model_dir)
        self.candidate_dir = self.storage.data_dir / "candidate_model"
        self._pending: dict[str, dict] = {}
        self._lock = threading.Lock()
        self.candidate: dict | None = None  # the uploaded model and its test results
        try:  # still there after a restart (e.g. an update): switch to it without uploading again
            if (self.candidate_dir / MODEL_FILE).exists():
                self.candidate = json.loads((self.candidate_dir / RESULT_FILE).read_text())
        except (OSError, ValueError):
            self.candidate = None
        self.importing: dict | None = None  # progress of a Roboflow dataset import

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
            if t["source"] not in TRAINED_SOURCES:
                continue  # an imported plate still to be checked
            path = self.storage.training_path(t["id"])
            if path.exists():
                out.append({"path": path, "name": f"images/u{t['id']}.jpg", "emirate": t["emirate"] or UNKNOWN,
                            "code": t["code"] or "", "number": t["number"], "source": t["source"],
                            "raw_ocr": "", "camera": t["source"]})
        for r in out:
            r["split"] = split_of(r["code"], r["number"])
        return out

    def summary(self) -> dict:
        rows = self.rows()
        by_emirate: dict[str, int] = {}
        for r in rows:
            by_emirate[r["emirate"]] = by_emirate.get(r["emirate"], 0) + 1
        uploads = self.storage.training_samples(limit=60, source="upload")
        counts = self.storage.training_counts()
        return {
            "total": len(rows), "good_size": GOOD_SIZE,
            "from_reads": sum(r["source"] == "read" for r in rows),
            "uploads": sum(r["source"] == "upload" for r in rows),
            "imported": counts.get("roboflow", 0), "to_check": counts.get(CHECK, 0),
            "importing": self.importing,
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
            if any(r["source"] == "roboflow" for r in self.rows()):
                urls = self.storage.get_setting("roboflow_sources", []) or []
                zf.writestr("ATTRIBUTION.txt", "Some pictures come from public Roboflow datasets "
                            "(see each dataset's licence, e.g. CC BY 4.0):\n" + "\n".join(urls) + "\n")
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
            plates.append(self._plate(raw.plate_bgr, raw.text, raw.region, raw.region_confidence))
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
        r = reads[0] if reads else None
        plate = self._plate(padded, r.text if r else "", r.region if r else None,
                            r.region_confidence if r else 0.0)
        with self._lock:
            pend["crops"].append(plate.pop("_jpeg"))
            plate["index"] = len(pend["crops"]) - 1
        return plate

    def _plate(self, crop: np.ndarray, text: str, region: str | None = None,
               region_confidence: float = 0.0) -> dict:
        jpeg = encode_jpeg(crop, 92)
        guess = {"emirate": UNKNOWN, "code": "", "number": ""}
        hints: set = set()
        fr = self.p.frame_from_text(text, 1.0) if text else None
        if fr and fr.candidates:
            cand = fr.candidates[0]
            c = cand.plate
            guess = {"emirate": c.emirate if c.emirate in EMIRATES else UNKNOWN, "code": c.code,
                     "number": c.number}
            hints = set(cand.emirate_hints or ())
        if guess["emirate"] == UNKNOWN:
            guess["emirate"] = self._emirate_guess(hints, region, region_confidence)
        return {"crop": _data_url(jpeg), "ocr": text, "guess": guess, "_jpeg": jpeg}

    def _emirate_guess(self, hints: set, region: str | None, region_confidence: float) -> str:
        """The emirate of a plate whose text doesn't settle it: what a trained UAE model sees
        (it reads the plate's design), else your usual emirate if it issues this kind of code
        (e.g. a code 4 is Abu Dhabi or Sharjah, never Dubai), else the likeliest that does."""
        if region in EMIRATES and region_confidence >= 0.5 and (not hints or region in hints):
            return region
        usual = self._usual_emirate()
        if not hints or usual in hints:
            return usual
        return next(e for e in LIKELIEST if e in hints) if any(e in hints for e in LIKELIEST) else usual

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

    # ------------------------------------------------- public datasets
    def start_import(self, zip_path: Path) -> dict:
        """Import a Roboflow YOLO export (see roboflow.py) in the background. Each photo is
        imported once (its brightness copies are skipped, and so is a second import)."""
        with self._lock:
            if self.importing and self.importing["state"] == "running":
                raise ValueError("An import is already running")
        try:
            zf = zipfile.ZipFile(zip_path)
            roles, pairs = roboflow.scan_zip(zf)
        except zipfile.BadZipFile as exc:
            zip_path.unlink(missing_ok=True)
            raise ValueError("Not a zip file") from exc
        except Exception:
            zip_path.unlink(missing_ok=True)
            raise
        done = set(self.storage.get_setting("roboflow_imported", []) or [])
        photos: dict[str, tuple[str, str]] = {}
        for img, label in pairs:
            photos.setdefault(roboflow.source_key(img), (img, label))
        todo = [(k, v) for k, v in photos.items() if k not in done]
        self.importing = {"state": "running", "photos": len(todo), "done": 0, "added": 0, "check": 0,
                          "no_plate": 0, "copies": len(pairs) - len(photos),
                          "already": len(photos) - len(todo), "error": ""}
        self._remember_source(zf)
        threading.Thread(target=self._import, args=(zf, zip_path, roles, todo, done),
                         daemon=True, name="import").start()
        return self.importing

    def _remember_source(self, zf: zipfile.ZipFile) -> None:
        import yaml
        try:
            name = next(n for n in zf.namelist() if n.endswith("data.yaml"))
            url = ((yaml.safe_load(zf.read(name)) or {}).get("roboflow") or {}).get("url")
        except Exception:  # noqa: BLE001
            return
        urls = self.storage.get_setting("roboflow_sources", []) or []
        if url and url not in urls:
            self.storage.set_setting("roboflow_sources", urls + [str(url)])

    def _import(self, zf, zip_path: Path, roles, todo, done: set) -> None:
        st = self.importing
        try:
            for i, (key, (img_name, label_name)) in enumerate(todo):
                waited = 0.0
                while self.p.busy() and waited < 60:  # cars first
                    time.sleep(0.5)
                    waited += 0.5
                self._import_photo(zf, roles, img_name, label_name, st)
                done.add(key)
                st["done"] = i + 1
                if i % 25 == 24:
                    self.storage.set_setting("roboflow_imported", sorted(done))
            st["state"] = "done"
            log.info("Imported a Roboflow dataset: %d plate(s) added, %d to check, %d photo(s) "
                     "without a readable plate", st["added"], st["check"], st["no_plate"])
        except Exception as exc:  # noqa: BLE001
            log.exception("Importing the dataset failed")
            st.update(state="failed", error=str(exc)[:200])
        finally:
            self.storage.set_setting("roboflow_imported", sorted(done))
            zf.close()
            zip_path.unlink(missing_ok=True)

    def _import_photo(self, zf, roles, img_name: str, label_name: str, st: dict) -> None:
        try:
            img = _decode(zf.read(img_name))
        except ValueError:
            st["no_plate"] += 1
            return
        boxes = roboflow.parse_labels(zf.read(label_name).decode("utf-8", "replace"), roles,
                                      img.shape[1], img.shape[0])
        plates = roboflow.group_plates(boxes)
        if not plates:
            st["no_plate"] += 1
        for part in plates:
            r = roboflow.read_plate(self.p.recognizer.read_text, img, part)
            crop = roboflow.plate_crop(img, part)
            if crop.size == 0:
                continue
            source = "roboflow" if r["sure"] else CHECK
            try:
                emirate, code, number = check_label(r["emirate"], r["code"], r["number"])
            except ValueError:
                emirate, code, number, source = r["emirate"], r["code"], r["number"], CHECK
            self.storage.add_training_sample(encode_jpeg(crop, 92), emirate, code, number, source)
            st["added" if source == "roboflow" else "check"] += 1

    def to_check(self, limit: int = 12) -> list[dict]:
        rows = self.storage.training_samples(limit=limit, source=CHECK)
        return [{k: t[k] for k in ("id", "emirate", "code", "number")} for t in rows]

    def confirm(self, sample_id: int, emirate: str, code: str, number: str) -> None:
        emirate, code, number = check_label(emirate, code, number)
        if not self.storage.update_training_sample(sample_id, CHECK, emirate=emirate, code=code,
                                                   number=number, source="roboflow"):
            raise KeyError("Already checked or removed")

    def remove_imported(self) -> int:
        if self.importing and self.importing["state"] == "running":
            raise ValueError("Wait for the import to finish")
        n = self.storage.delete_training_source(("roboflow", CHECK))
        self.storage.set_setting("roboflow_imported", [])
        self.storage.set_setting("roboflow_sources", [])
        self.importing = None
        return n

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
        (self.candidate_dir / RESULT_FILE).write_text(json.dumps(result))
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
