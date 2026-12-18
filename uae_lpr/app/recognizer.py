"""Plate detection + OCR (ONNX, CPU friendly)."""

from __future__ import annotations

import logging
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .emirate import red_marks
from .platefix import code_composites, near, rectify

log = logging.getLogger(__name__)


@dataclass
class RawRead:
    text: str
    confidence: float  # mean per-character OCR probability
    char_confidences: list[float]
    detector_confidence: float
    plate_bgr: np.ndarray  # padded plate crop (for UI / dataset / emirate features)
    ocr_bgr: np.ndarray  # tight crop as fed to the OCR
    region: str | None = None  # emirate, from a custom UAE model's region head
    region_confidence: float = 0.0
    box: tuple[float, float, float, float] | None = None  # the plate, in image pixels


def _pad_box(box, shape, pad: float) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    x1 = int(max(0, x1 - w * pad))
    y1 = int(max(0, y1 - h * pad))
    x2 = int(min(shape[1], x2 + w * pad))
    y2 = int(min(shape[0], y2 + h * pad))
    return x1, y1, x2, y2


def encode_jpeg(img: np.ndarray, quality: int = 90, max_width: int | None = None) -> bytes:
    if max_width and img.shape[1] > max_width:
        scale = max_width / img.shape[1]
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


GPU_DEVICE = "/dev/dri/renderD128"


def provider_plans(device: str, available: list[str], gpu_present: bool,
                   cache_dir: str | None = None) -> list[tuple[str, list, list]]:
    """Execution-provider setups to try, best first: (name, detector, OCR providers).

    ``device`` is the add-on option: auto | intel_gpu | openvino_cpu | cpu.
    Every plan list ends with plain CPU so a missing GPU driver never stops the add-on.
    """
    plans: list[tuple[str, list, list]] = []
    has_ov = "OpenVINOExecutionProvider" in available

    def ov(dev: str, precision: str | None = None) -> list:
        opts = {"device_type": dev}
        if precision:
            opts["precision"] = precision
        if cache_dir and dev == "GPU":
            opts["cache_dir"] = cache_dir  # compiled GPU kernels survive restarts
        return [("OpenVINOExecutionProvider", opts), "CPUExecutionProvider"]

    if device != "cpu" and has_ov:
        if device == "intel_gpu" or (device == "auto" and gpu_present):
            gpu = ov("GPU")
            plans.append(("openvino-gpu", gpu, gpu))
            # Some GPU driver/plugin versions fail to compile the detector's end2end
            # head in FP16; FP32 avoids that on most of them.
            gpu32 = ov("GPU", "FP32")
            plans.append(("openvino-gpu-fp32", gpu32, gpu32))
            # Last GPU option: detector on the CPU, OCR on the GPU.
            plans.append(("openvino-cpu+gpu", ov("CPU"), gpu))
        plans.append(("openvino-cpu", ov("CPU"), ov("CPU")))
    plans.append(("cpu", ["CPUExecutionProvider"], ["CPUExecutionProvider"]))
    return plans


def prefer_remembered(plans: list, state: Path | None, stamp: str) -> list:
    """Move the plan that worked last time (for this version + option) to the front."""
    try:
        saved_stamp, name = state.read_text().strip().split("\n")[:2]
    except (AttributeError, OSError, ValueError):
        return plans
    if saved_stamp != stamp:
        return plans
    i = next((i for i, p in enumerate(plans) if p[0] == name), None)
    return plans if i is None else [plans[i]] + plans[:i] + plans[i + 1:]


def remember(state: Path | None, stamp: str, name: str) -> None:
    if state is None:
        return
    try:
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_text(f"{stamp}\n{name}\n")
    except OSError:
        pass


class Recognizer:
    def __init__(self, ocr_model: str, detector_model: str, detector_threshold: float,
                 custom_model_dir: str | None = None, device: str = "auto",
                 cache_dir: str | None = None) -> None:
        import onnxruntime as ort
        from fast_alpr import ALPR  # heavy import, keep lazy for tests

        kwargs: dict = {
            "detector_model": detector_model,
            "detector_conf_thresh": detector_threshold,
            "ocr_device": "cpu",
        }
        self.model_name = ocr_model
        if custom_model_dir:
            onnx = sorted(Path(custom_model_dir).glob("*.onnx"))
            yaml = sorted(Path(custom_model_dir).glob("*.yaml"))
            if onnx and yaml:
                kwargs.update(ocr_model=None, ocr_model_path=str(onnx[-1]),
                              ocr_config_path=str(yaml[-1]))
                self.model_name = f"custom:{onnx[-1].name}"
            else:
                log.warning("custom_model enabled but no .onnx + .yaml found in %s; "
                            "using %s", custom_model_dir, ocr_model)
        kwargs.setdefault("ocr_model", ocr_model)
        self.builtin_model = ocr_model
        log.info("Loading detector %s and OCR %s", detector_model, self.model_name)
        plans = provider_plans(device, ort.get_available_providers(),
                               Path(GPU_DEVICE).exists(), cache_dir)
        # Start with the plan that worked last time, so known-bad GPU attempts (and
        # their alarming error output) are skipped. Re-probe after an add-on update.
        state = Path(cache_dir).parent / "device.txt" if cache_dir else None
        stamp = f"{os.environ.get('UAE_LPR_VERSION', '')}|{device}"
        plans = prefer_remembered(plans, state, stamp)
        self.alpr = None
        for name, det_providers, ocr_providers in plans:
            try:
                alpr = ALPR(**kwargs, detector_providers=det_providers,
                            ocr_providers=ocr_providers)
                # ONNX Runtime does not raise when a provider fails to start (e.g. no
                # GPU driver): it logs an error and silently uses the CPU. Check what
                # each model session really got.
                for sess, providers in ((alpr.detector.detector.model, det_providers),
                                        (alpr.ocr.ocr_model.model, ocr_providers)):
                    first = providers[0]
                    wanted = first if isinstance(first, str) else first[0]
                    if sess.get_providers()[0] != wanted:
                        raise RuntimeError(f"{wanted} did not start")
                # Run once: GPU plugins can fail only at first inference.
                alpr.predict(np.zeros((384, 640, 3), np.uint8))
                alpr.ocr.predict(np.full((64, 128, 3), 255, np.uint8))
                self.alpr, self.device = alpr, name
                self._ocr_providers = ocr_providers
                remember(state, stamp, name)
                break
            except Exception as exc:  # noqa: BLE001
                log.warning("Inference device %s unavailable (%s), trying the next one",
                            name, str(exc).splitlines()[0][:200])
        if self.alpr is None:
            raise RuntimeError("Could not initialise the plate models on any device")
        log.info("Running models on: %s", self.device)
        self._last_number = ""
        self._check_ocr = None  # the built-in model, as a second opinion on a trained one
        self._lock = threading.Lock()  # ONNX sessions are fine, but keep CPU use bounded

    # ------------------------------------------------- switching OCR models
    def load_ocr(self, model_path, config_path=None):
        """An OCR model on the same device as the current one (not used yet)."""
        from fast_alpr.default_ocr import DefaultOCR
        kw = {"model_path": str(model_path), "config_path": str(config_path)} if config_path \
            else {"hub_ocr_model": model_path}
        ocr = DefaultOCR(providers=getattr(self, "_ocr_providers", None), **kw)
        ocr.predict(np.full((64, 128, 3), 255, np.uint8))  # fails now rather than on a car
        return ocr

    def use_ocr(self, model_path, config_path) -> str:
        """Read plates with your trained model from now on."""
        ocr = self.load_ocr(model_path, config_path)
        with self._lock:
            self.alpr.ocr = ocr
            self.model_name = f"custom:{Path(model_path).name}"
        return self.model_name

    def use_builtin(self) -> str:
        ocr = self.load_ocr(self.builtin_model)
        with self._lock:
            self.alpr.ocr = ocr
            self.model_name = self.builtin_model
        return self.model_name

    def read_with(self, ocr, image: np.ndarray) -> list[RawRead]:
        """Read a plate picture with ``ocr`` (None: the current model), for testing a
        trained model. The plate is found by the detector; a picture where it finds
        none is read as one plate."""
        with self._lock:
            current = self.alpr.ocr
            try:
                if ocr is not None:
                    self.alpr.ocr = ocr
                reads = self._recognize(image, None, False, 0.1)
                if not reads:
                    h, w = image.shape[:2]
                    reads = self._recognize(image, (0, 0, w, h), True, 0.1)
                return reads
            finally:
                self.alpr.ocr = current

    def second_opinion(self, crop: np.ndarray) -> str | None:
        """The built-in model's read of a plate picture while a trained model reads the
        plates ("" when it reads nothing), or None when there is no second model to ask.
        A model trained on your own cars can answer one of your plates for a picture with
        no readable plate in it; two models trained apart don't invent the same plate."""
        if not str(self.model_name).startswith("custom:") or crop is None or crop.size == 0:
            return None
        if self._check_ocr is None:
            try:
                self._check_ocr = self.load_ocr(self.builtin_model)
            except Exception as exc:  # noqa: BLE001
                log.warning("Built-in OCR unavailable as a second opinion: %s", exc)
                self._check_ocr = False
        if not self._check_ocr:
            return None
        if crop.shape[1] < 160:
            scale = 160 / crop.shape[1]
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        with self._lock:
            res = self._check_ocr.predict(crop)
        return (res.text or "") if res is not None else ""

    def read_text(self, crop: np.ndarray) -> tuple[str, float] | None:
        """The OCR's plain read of a picture (no code or number fixes): text and the
        lowest character confidence. For reading the parts of a plate on their own."""
        if crop.size == 0 or crop.shape[0] < 6 or crop.shape[1] < 6:
            return None
        if crop.shape[1] < 160:
            scale = 160 / crop.shape[1]
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        with self._lock:
            res = self.alpr.ocr.predict(crop)
        if res is None or not res.text:
            return None
        confs = res.confidence if isinstance(res.confidence, list) else [float(res.confidence)]
        confs = [float(c) for c in confs[: len(res.text)]] or [0.0]
        return res.text, min(confs)

    def _ocr(self, crop: np.ndarray, left_context: np.ndarray | None = None
             ) -> tuple[str, float, list[float], str | None, float] | None:
        if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 16:
            return None
        res = self.alpr.ocr.predict(crop)
        if res is None or not res.text:
            return None
        confs = res.confidence if isinstance(res.confidence, list) else [float(res.confidence)]
        confs = [float(c) for c in confs[: len(res.text)]] or [0.0]
        text = res.text
        if text.isdigit() and len(text) > 5:
            # Too long for a UAE number (repeated digits on a tilted plate), unless it
            # is an Abu Dhabi code + number: read the straightened plate instead.
            fixed = self._reread_straight(crop)
            if fixed:
                text, confs = fixed
        if text.isdigit() and len(text) <= 5:
            self._last_number = text
            code = self._reread_code_box(crop, left_context) or self._read_small_code(crop, text)
            if code:
                text = f"{code[0]} {text}"  # explicit split for the plate grammar
                confs = code[1] + confs
        if text.isdigit() and 4 <= len(text) <= 7:
            split = self._split_abu_dhabi_code(crop, text)
            if split:
                text = f"{split[0]} {split[1]}"
        # A number code read from a coloured box (e.g. a trained model reading the white
        # "21" on red as "17"): check it against the box read on its own.
        flat = text.replace(" ", "")
        if flat.isdigit() and 1 <= len(flat) <= 7:
            if " " in text:
                numbers = [text.split(" ")[1]]
            else:  # the code may be in front (1-2 digits), or missing
                numbers = [flat[k:] for k in (0, 1, 2) if 1 <= len(flat) - k <= 5]
            box = self._code_box_digits(crop, left_context, numbers, seen=flat)
            if box and f"{box[0]} {box[1]}" != text:
                text, confs = f"{box[0]} {box[1]}", box[2]
        return text, float(np.mean(confs)), confs, res.region, float(res.region_confidence or 0.0)

    def _reread_straight(self, crop: np.ndarray) -> tuple[str, list[float]] | None:
        if red_marks(crop, box=True)[1] == "logo":
            return None  # Abu Dhabi: code and number together, split below
        plate = rectify(crop)
        res = self.alpr.ocr.predict(plate) if plate is not None else None
        if res is None or not res.text.isdigit() or not 3 <= len(res.text) <= 5:
            return None
        confs = res.confidence if isinstance(res.confidence, list) else [float(res.confidence)]
        confs = [float(c) for c in confs[: len(res.text)]]
        return (res.text, confs) if min(confs) >= 0.6 else None

    def _read_small_code(self, crop: np.ndarray, number: str) -> tuple[str, list[float]] | None:
        """The small code letter of a Dubai-style plate (e.g. the "K" under DUBAI),
        which the OCR skips: read again with the code enlarged beside the number
        (see platefix). Accepted only when every composite that reads a code agrees
        on it, it is confident, and the number read with it matches this one."""
        plate = rectify(crop)
        if plate is None:
            return None
        found: list[tuple[str, list[float]]] = []
        for comp in code_composites(plate):
            res = self.alpr.ocr.predict(comp)
            if res is None or not res.text:
                continue
            m = re.fullmatch(r"([A-Z]{1,2})(\d{1,6})", res.text)
            if not m or not near(m.group(2), number):
                continue
            confs = res.confidence if isinstance(res.confidence, list) else [float(res.confidence)]
            confs = [float(c) for c in confs[: len(m.group(1))]]
            if confs and min(confs) >= 0.8:
                found.append((m.group(1), confs))
                if len({c for c, _ in found}) > 1:
                    return None  # the composites disagree: don't guess
                if len(found) == 2:
                    break  # two agree: enough
        if not found:
            return None
        return found[0]

    def _split_abu_dhabi_code(self, crop: np.ndarray, text: str) -> tuple[str, str] | None:
        """On a long Abu Dhabi plate the code (1-50) sits left of the red logo and
        the number right of it, and the OCR reads them as one ("50369"). Read the
        part right of the logo on its own; if it is the end of the text, the rest
        is the code. Only on plates with the red logo, so other plates (where a
        number is never split) are not touched."""
        h, w = crop.shape[:2]
        if w < 2.5 * h:
            return None  # two-row plate: the code is on its own row
        _, shape, span = red_marks(crop, box=True)
        if shape != "logo" or span is None or span[1] > 0.5:
            return None
        bw = 255 - self._binarize(crop)  # ink = white
        n, _, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
        start = int(span[1] * w)
        tall = [stats[i] for i in range(1, n)
                if stats[i, cv2.CC_STAT_LEFT] > start and 0.45 * h < stats[i, cv2.CC_STAT_HEIGHT] < 0.95 * h]
        if not tall:
            return None
        x1 = max(start, min(int(c[cv2.CC_STAT_LEFT]) for c in tall) - int(0.03 * w))
        # Paint the code and logo over with the plate's background: the OCR reads
        # best a whole plate, not a narrow strip.
        masked = crop.copy()
        px = masked.reshape(-1, 3)
        lum = px.mean(axis=1)
        masked[:, : x1] = np.median(px[lum >= np.percentile(lum, 60)], axis=0)
        res = self.alpr.ocr.predict(masked)
        if res is None or not res.text.isdigit():
            return None
        confs = res.confidence if isinstance(res.confidence, list) else [float(res.confidence)]
        number = res.text
        code = text[: len(text) - len(number)]
        if not text.endswith(number) or not code or min(float(c) for c in confs[: len(number)]) < 0.8:
            return None
        if code.startswith("0") or not 1 <= int(code) <= 50 or number.startswith("0"):
            return None
        return code, number

    @staticmethod
    def _binarize(img: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return 255 - bw if bw.mean() < 128 else bw  # always dark text on light

    @staticmethod
    def _saturated_run(img: np.ndarray, from_right: bool) -> tuple[int, int] | None:
        """Column span of a strongly coloured box at the left edge of ``img``
        (or touching its right edge when ``from_right``)."""
        sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1].mean(axis=0)
        hot = sat > 70
        w = len(hot)
        if from_right:
            idx = np.where(hot[::-1][: max(3, w // 4)])[0]
            if not len(idx):
                return None
            stop = w - idx[0]
            start = stop
            while start > 0 and hot[start - 1]:
                start -= 1
            return start, stop
        idx = np.where(hot[: max(3, int(w * 0.15))])[0]
        if not len(idx):
            return None
        start = int(idx[0])
        stop = start
        while stop < w and hot[stop]:
            stop += 1
        return start, stop

    def _reread_code_box(self, crop: np.ndarray, left_context: np.ndarray | None
                         ) -> tuple[str, list[float]] | None:
        """Abu Dhabi/Sharjah category numbers sit in a coloured box (often white on
        red) that generic OCR models skip and the plate detector often leaves
        out. Rebuild the plate as dark-on-light text (code box + number) and
        OCR it again; accept the result only if it adds a 1-2 digit prefix."""
        h, w = crop.shape[:2]
        if w < 2 * h:  # square two-row plates: code is above the number, already read
            return None
        composite = None
        run = self._saturated_run(crop, from_right=False)
        if run and run[1] - run[0] >= 0.08 * w and run[1] < 0.5 * w:
            composite = np.hstack([self._binarize(crop[:, : run[1]]),
                                   self._binarize(crop[:, run[1]:])])
        elif left_context is not None and left_context.shape[1] >= 8:
            run = self._saturated_run(left_context, from_right=True)
            if run and run[1] - run[0] >= 0.4 * h:
                composite = np.hstack([self._binarize(left_context[:, run[0]: run[1]]),
                                       self._binarize(crop)])
        if composite is None:
            return None
        before = self._last_number
        res = self.alpr.ocr.predict(cv2.cvtColor(composite, cv2.COLOR_GRAY2BGR))
        if res is None or not res.text.isdigit():
            return None
        confs = res.confidence if isinstance(res.confidence, list) else [float(res.confidence)]
        confs = [float(c) for c in confs[: len(res.text)]]
        extra = len(res.text) - len(before)
        if extra not in (1, 2) or not res.text.endswith(before) or res.text.startswith("0"):
            return None
        if float(np.mean(confs[:extra])) < 0.6:
            return None
        return res.text[:extra], confs[:extra]

    @staticmethod
    def _ink_box(bw: np.ndarray, lo: float, hi: float, max_w: float = 1.0):
        """Bounds (x1, y1, x2, y2) of the biggest dark characters: ``lo``-``hi`` of the
        height tall, and at least 60% as tall as the tallest of them (not small print)."""
        h, w = bw.shape[:2]
        n, _, st, _ = cv2.connectedComponentsWithStats(255 - bw, 8)
        parts = [st[i] for i in range(1, n) if lo * h < st[i, cv2.CC_STAT_HEIGHT] < hi * h
                 and st[i, cv2.CC_STAT_WIDTH] < max_w * w]
        if not parts:
            return None
        tallest = max(int(c[cv2.CC_STAT_HEIGHT]) for c in parts)
        parts = [c for c in parts if c[cv2.CC_STAT_HEIGHT] >= 0.6 * tallest]
        return (min(int(c[0]) for c in parts), min(int(c[1]) for c in parts),
                max(int(c[0] + c[2]) for c in parts), max(int(c[1] + c[3]) for c in parts))

    def _code_box_digits(self, crop: np.ndarray, left_context: np.ndarray | None,
                         numbers: list[str], seen: str = "") -> tuple[str, str, list[float]] | None:
        """The 1-2 digit code in a coloured box (Abu Dhabi, Sharjah: white on red), read on
        its own: its digits, dark on light, enlarged beside the plate's big digits only (the
        emirate name between them confuses the OCR). Returns (code, number, confidences),
        accepted only when its number is one of ``numbers`` (the first read's possible
        numbers) or one digit from it, and the code digits are confident."""
        h, w = crop.shape[:2]
        if w < 2 * h or not numbers:
            return None
        box, rest = None, crop
        run = self._saturated_run(crop, from_right=False)
        if run and run[1] >= 0.5 * w:
            run = None
        ctx = None
        if left_context is not None and left_context.shape[1] >= 8 and \
                left_context.shape[0] == h:
            ctx = self._saturated_run(left_context, from_right=True)
            ctx = ctx if ctx and ctx[1] >= left_context.shape[1] - 2 else None
        if run and run[0] == 0 and ctx:
            # The detector cut through the box: its left part lies just outside the plate.
            box = np.hstack([left_context[:, ctx[0]:], crop[:, :run[1]]])
            rest = crop[:, run[1]:]
        elif run and run[1] - run[0] >= 0.06 * w:
            box, rest = crop[:, run[0]:run[1]], crop[:, run[1]:]
        elif ctx and ctx[1] - ctx[0] >= 0.4 * h:
            box = left_context[:, ctx[0]:ctx[1]]
            if run and run[0] == 0:
                rest = crop[:, run[1]:]
        if box is None or box.size == 0 or box.shape[1] < 0.3 * h:
            return None
        hsv = cv2.cvtColor(box, cv2.COLOR_BGR2HSV)
        hot = hsv[..., 1] > 70
        hue = float(np.median(hsv[..., 0][hot])) if hot.any() else -1.0
        if not (0 <= hue <= 25 or hue >= 160):
            return None  # not a red/orange code box (e.g. Dubai's coloured logo)
        code_bw, num_bw = self._binarize(box), self._binarize(rest)
        cb = self._ink_box(code_bw, 0.2, 0.95)
        nb = self._ink_box(num_bw, 0.2, 0.95, max_w=0.3)
        if cb is None or nb is None:
            return None
        if cb[3] - cb[1] < 0.5 * (nb[3] - nb[1]):
            return None  # specks (e.g. a red car beside the plate), not code digits
        code = code_bw[max(0, cb[1] - 3):cb[3] + 3, max(0, cb[0] - 3):cb[2] + 3]
        num = num_bw[max(0, nb[1] - 5):nb[3] + 5, max(0, nb[0] - 8):nb[2] + 8]
        nh = num.shape[0]
        if code.size == 0 or nh < 8:
            return None
        code = cv2.resize(code, (max(1, round(code.shape[1] * nh / code.shape[0])), nh),
                          interpolation=cv2.INTER_CUBIC)
        line = np.hstack([code, np.full((nh, max(6, nh // 4)), 255, np.uint8), num])
        line = cv2.copyMakeBorder(line, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=255)
        res = self.alpr.ocr.predict(cv2.cvtColor(line, cv2.COLOR_GRAY2BGR))
        if res is None or not res.text.isdigit() or res.text.startswith("0") or \
                res.text == "".join(numbers[:1]) or res.text in seen:
            return None  # the box added nothing to what was read before
        confs = res.confidence if isinstance(res.confidence, list) else [float(res.confidence)]
        confs = [float(c) for c in confs[: len(res.text)]]
        def agrees(number: str) -> int:  # 2: a number read before, 1: one digit off it
            if number in numbers:
                return 2
            return int(any(len(n) == len(number) >= 4 and near(number, n) for n in numbers))

        options = [(agrees(res.text[k:]), k) for k in (1, 2)  # the code is 1 or 2 digits
                   if 1 <= len(res.text) - k <= 5 and res.text[k] != "0"]
        for score, k in sorted(options, reverse=True):
            number = res.text[k:]
            if score:
                code_confs = confs[:k]
                if code_confs and min(code_confs) >= 0.7:
                    return res.text[:k], number, confs
        return None

    def recognize(self, image: np.ndarray, roi=None, roi_is_plate: bool = False,
                  vehicle_pad: float = 0.1) -> list[RawRead]:
        """Read every plate in ``image``.

        ``roi`` is an (x1, y1, x2, y2) box in image pixels: the vehicle box from
        Frigate, or the plate box itself when ``roi_is_plate`` is true.
        """
        with self._lock:
            return self._recognize(image, roi, roi_is_plate, vehicle_pad)

    def _recognize(self, image, roi, roi_is_plate, vehicle_pad) -> list[RawRead]:
        if roi_is_plate and roi is not None:
            x1, y1, x2, y2 = _pad_box(roi, image.shape, 0.05)
            tight = image[y1:y2, x1:x2]
            if tight.shape[1] < 160:  # small plate: upscale helps the OCR
                scale = 160 / max(1, tight.shape[1])
                tight = cv2.resize(tight, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            r = self._ocr(tight)
            if r:
                px1, py1, px2, py2 = _pad_box(roi, image.shape, 0.2)
                return [RawRead(r[0], r[1], r[2], 1.0, image[py1:py2, px1:px2].copy(), tight,
                                r[3], r[4], tuple(float(v) for v in roi))]
            return []

        ox, oy, region = 0, 0, image
        if roi is not None:
            ox, oy, x2, y2 = _pad_box(roi, image.shape, vehicle_pad)
            region = image[oy:y2, ox:x2]
        if region.size == 0:
            return []
        scale = 1.0
        if region.shape[1] < 640:  # the detector works at 384-640px
            scale = 640 / region.shape[1]
            region = cv2.resize(region, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        out: list[RawRead] = []
        for det in self.alpr.detector.predict(region):
            b = det.bounding_box
            box = (b.x1, b.y1, b.x2, b.y2)
            tx1, ty1, tx2, ty2 = _pad_box(box, region.shape, 0.0)
            tight = region[ty1:ty2, tx1:tx2]
            left = region[ty1:ty2, max(0, tx1 - int(1.1 * (ty2 - ty1))):tx1]
            r = self._ocr(tight, left)
            if not r:
                continue
            px1, py1, px2, py2 = _pad_box(box, region.shape, 0.2)
            out.append(RawRead(r[0], r[1], r[2], float(det.confidence),
                               region[py1:py2, px1:px2].copy(), tight.copy(), r[3], r[4],
                               (ox + b.x1 / scale, oy + b.y1 / scale,
                                ox + b.x2 / scale, oy + b.y2 / scale)))
        return out
