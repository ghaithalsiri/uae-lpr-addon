"""Training tab: labelled photos, the dataset, testing and switching trained models."""
import csv
import io
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "uae_lpr"))

from app.config import DEFAULTS, Settings  # noqa: E402
from app.emirate import EmirateClassifier  # noqa: E402
from app.learning import Knowledge  # noqa: E402
from app.processor import Processor  # noqa: E402
from app.recognizer import RawRead  # noqa: E402
from app.storage import Storage  # noqa: E402
from app.training import check_label, split_of  # noqa: E402


def plate_picture(shade=235):
    img = np.full((60, 220, 3), shade, np.uint8)
    cv2.putText(img, "12345", (60, 45), cv2.FONT_HERSHEY_DUPLEX, 1.2, (10, 10, 10), 2)
    return img


class TrainStub:
    """Reads plates as ``text`` (the current model) or as the loaded model's text."""
    model_name = "cct-s-v2-global-model"
    builtin_model = "cct-s-v2-global-model"

    def __init__(self):
        self.text = "12345"   # the current model misses the code
        self.loaded = []

    def _read(self, text, img):
        return [RawRead(text, 0.9, [0.9] * len(text), 0.9, img, img, "DXB" if text[0].isalpha() else None, 0.9)]

    def recognize(self, image, roi=None, roi_is_plate=False):
        return self._read(self.text, image) if self.text else []

    def load_ocr(self, model, config=None):
        if b"broken" in Path(model).read_bytes() if config else False:
            raise RuntimeError("Invalid ONNX model\nmore")
        self.loaded.append(model)
        return "A12345"  # the trained model reads the code

    def read_with(self, ocr, image):
        return self._read(ocr or self.text, image)

    def use_ocr(self, model, config):
        self.text, self.model_name = "A12345", f"custom:{Path(model).name}"
        return self.model_name

    def use_builtin(self):
        self.text, self.model_name = "12345", self.builtin_model
        return self.model_name


@pytest.fixture
def proc(tmp_path):
    settings = Settings(raw=dict(DEFAULTS), data_dir=tmp_path / "data", share_dir=tmp_path / "share")
    settings.data_dir.mkdir()
    storage = Storage(settings.data_dir)
    knowledge = Knowledge()
    clf = EmirateClassifier()
    storage.load_into(knowledge, clf, [{"plate": "DXB A 12345", "name": "My car"}])
    return Processor(settings, storage, knowledge, clf, TrainStub())


@pytest.fixture
async def client(proc, aiohttp_client):
    from app.web import build_app

    async def run_in_thread(fn, *a):
        return fn(*a)
    return await aiohttp_client(build_app(proc, run_in_thread), headers={"X-UAE-LPR": "1"})


def jpeg(img):
    return cv2.imencode(".jpg", img)[1].tobytes()


def test_check_label():
    assert check_label("dxb", "a", "12345") == ("DXB", "A", "12345")
    assert check_label("", "", "777") == ("UNK", "", "777")
    assert check_label("AUH", "14", "52731") == ("AUH", "14", "52731")
    for bad in (("DXB", "A", "012345"), ("DXB", "A", "123456"), ("DXB", "ABC", "1"), ("DXB", "A", "")):
        with pytest.raises(ValueError):
            check_label(*bad)


def test_split_is_by_plate_and_fixed():
    assert split_of("A", "12345") == split_of("A", "12345")
    splits = [split_of("A", str(n)) for n in range(1000, 1700)]
    assert 0.08 < splits.count("val") / len(splits) < 0.22


async def test_upload_label_and_download(proc, client):
    data = aiohttp_form(jpeg(np.full((400, 600, 3), 90, np.uint8)))
    up = await (await client.post("/api/training/upload", data=data)).json()
    assert up["plates"] and up["plates"][0]["ocr"] == "12345" and up["photo"].startswith("data:image/jpeg")
    assert up["plates"][0]["guess"]["number"] == "12345"
    ok = await client.post("/api/training/samples", json={
        "token": up["token"], "index": 0, "emirate": "DXB", "code": "A", "number": "12345"})
    assert ok.status == 200
    bad = await client.post("/api/training/samples", json={
        "token": up["token"], "index": 0, "emirate": "DXB", "code": "A", "number": "0123"})
    assert bad.status == 400 and "digits" in (await bad.json())["error"]
    gone = await client.post("/api/training/samples", json={"token": "nope", "index": 0, "number": "1"})
    assert gone.status == 400 and "expired" in (await gone.json())["error"]

    # A plate the detector missed: boxed by hand.
    box = await (await client.post("/api/training/crop", json={"token": up["token"],
                                                               "box": [100, 100, 300, 160]})).json()
    assert box["index"] == 1 and box["crop"].startswith("data:image/jpeg")
    tiny = await client.post("/api/training/crop", json={"token": up["token"], "box": [1, 1, 3, 3]})
    assert tiny.status == 400

    summary = await (await client.get("/api/training")).json()
    assert summary["uploads"] == 1 and summary["by_emirate"] == {"DXB": 1}
    sid = summary["recent_uploads"][0]["id"]
    assert (await client.get(f"/api/training/image/{sid}")).status == 200

    z = zipfile.ZipFile(io.BytesIO(await (await client.get("/api/dataset.zip")).read()))
    meta = list(csv.DictReader(io.StringIO(z.read("metadata.csv").decode())))
    assert [(m["code"], m["number"], m["source"], m["split"]) for m in meta] == [
        ("A", "12345", "upload", split_of("A", "12345"))]
    assert meta[0]["image_path"] in z.namelist()

    assert (await (await client.delete(f"/api/training/samples/{sid}")).json())["ok"]
    assert (await (await client.get("/api/training")).json())["uploads"] == 0


def aiohttp_form(data: bytes):
    import aiohttp
    form = aiohttp.FormData()
    form.add_field("file", data, filename="photo.jpg", content_type="image/jpeg")
    return form


def test_full_reads_of_your_plates_are_training_data(proc):
    st = proc.storage
    crop = jpeg(plate_picture())
    exact = st.insert_read(camera="gate", emirate="DXB", code="A", number="12345", status="auto",
                           match_via="exact", crop_jpeg=crop)
    st.insert_read(camera="gate", emirate="DXB", code="", number="777", status="auto",
                   match_via=None, crop_jpeg=crop)             # unverified: not training data
    fixed = st.insert_read(camera="gate", emirate="SHJ", code="2", number="4321", status="corrected",
                           crop_jpeg=crop)
    assert {r["id"] for r in st.training_reads()} == {exact, fixed}


async def test_trained_model_tested_then_switched(proc, client):
    for i in range(3):
        proc.storage.add_training_sample(jpeg(plate_picture(230 + i)), "DXB", "A", "12345")
    form = aiohttp_form_files({"uae_ocr.onnx": b"onnx-bytes",
                               "uae_ocr_plate_config.yaml": b"max_plate_slots: 10\nalphabet: '0123'\n"})
    res = await (await client.post("/api/training/model", data=form)).json()
    assert res["current"]["plate_pct"] == 0 and res["new"]["plate_pct"] == 100
    assert res["current"]["misses"][0] == {"want": "A12345", "got": "12345"}
    assert res["new"]["emirate_pct"] == 100 and res["pictures"] == 3
    summary = await (await client.get("/api/training")).json()
    assert summary["candidate"]["new"]["plate_pct"] == 100 and not summary["custom_active"]

    act = await (await client.post("/api/training/model/activate")).json()
    assert act["model"] == "custom:uae_ocr.onnx"
    assert (proc.s.custom_model_dir / "uae_ocr.onnx").read_bytes() == b"onnx-bytes"
    assert proc.storage.get_setting("ocr") == "custom"
    summary = await (await client.get("/api/training")).json()
    assert summary["custom_active"] and summary["candidate"] is None

    back = await (await client.post("/api/training/model/builtin")).json()
    assert back["model"] == "cct-s-v2-global-model" and proc.storage.get_setting("ocr") == "builtin"


async def test_bad_model_files(client):
    only = await client.post("/api/training/model", data=aiohttp_form_files({"uae_ocr.onnx": b"x"}))
    assert only.status == 400 and "both files" in (await only.json())["error"]
    form = aiohttp_form_files({"m.onnx": b"broken", "c.yaml": b"max_plate_slots: 1\nalphabet: 'A'"})
    r = await client.post("/api/training/model", data=form)
    assert r.status == 400 and "doesn't load" in (await r.json())["error"]
    nothing = await client.post("/api/training/model/activate")
    assert nothing.status == 400


def aiohttp_form_files(files: dict):
    import aiohttp
    form = aiohttp.FormData()
    for name, data in files.items():
        form.add_field("file", data, filename=name, content_type="application/octet-stream")
    return form


def test_emirate_guess_for_a_letter_code(proc):
    from app.training import Training
    t = Training(proc)
    assert t._plate(plate_picture(), "K31642")["guess"]["emirate"] == "UNK"  # nothing to go by
    rid = proc.storage.insert_read(camera="gate", emirate="SHJ", code="2", number="4321", status="corrected")
    assert rid and t._plate(plate_picture(), "K31642")["guess"]["emirate"] == "SHJ"  # your usual emirate
    proc.s.raw["default_emirate"] = "DXB"
    assert t._plate(plate_picture(), "K31642")["guess"] == {"emirate": "DXB", "code": "K", "number": "31642"}
