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

    def read_text(self, crop):
        """Pictures are painted: 200 = the code "A", 100 = the number 12345, 60 = a
        number the OCR isn't sure of."""
        if (crop == 60).any():
            return "12346", 0.1
        if (crop == 200).any():
            return "A12345", 0.95
        if (crop == 100).any():
            return "12345", 0.95
        return None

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
    from app.training import Training
    assert Training(proc).candidate == summary["candidate"]  # kept across a restart

    act = await (await client.post("/api/training/model/activate")).json()
    assert act["model"] == "custom:uae_ocr.onnx"
    # Kept with the add-on's data: /share is mounted read-only.
    assert (proc.s.data_dir / "models" / "uae_ocr.onnx").read_bytes() == b"onnx-bytes"
    assert not (proc.s.custom_model_dir / "uae_ocr.onnx").exists()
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
    guess = lambda text, *region: t._plate(plate_picture(), text, *region)["guess"]  # noqa: E731
    assert guess("K31642")["emirate"] == "DXB"  # a letter code: most are Dubai
    assert guess("413447") == {"emirate": "AUH", "code": "4", "number": "13447"}  # never Dubai
    rid = proc.storage.insert_read(camera="gate", emirate="SHJ", code="2", number="4321", status="corrected")
    assert rid and guess("413447")["emirate"] == "SHJ"  # your usual emirate, as it issues code 4
    assert guess("K31642")["emirate"] == "DXB"  # Sharjah doesn't issue letter codes
    assert guess("413447", "AUH", 0.9)["emirate"] == "AUH"  # a trained model sees the design
    assert guess("413447", "AUH", 0.3)["emirate"] == "SHJ"  # ... when it is sure
    assert guess("413447", "DXB", 0.9)["emirate"] == "SHJ"  # ... of an emirate that issues the code
    proc.s.raw["default_emirate"] = "DXB"
    assert guess("K31642") == {"emirate": "DXB", "code": "K", "number": "31642"}
    assert guess("413447")["emirate"] == "AUH"


# ------------------------------------------------------ Roboflow dataset import
NAMES = ['Abu Dhabi', 'Ajman', 'Dubai', 'Fujairah', 'Plate Code', 'Plate Number',
         'Ras El Khaima', 'Sharjah', 'Umm Al Quwain']


def yolo(cls, x1, y1, x2, y2, size=640):
    return f"{cls} {(x1 + x2) / 2 / size} {(y1 + y2) / 2 / size} {(x2 - x1) / size} {(y2 - y1) / size}"


def roboflow_zip(path, names=NAMES):
    good = np.full((640, 640, 3), 130, np.uint8)
    good[300:340, 300:420] = 100   # the number
    good[300:340, 230:260] = 200   # the code
    good[270:295, 300:420] = 30    # "DUBAI"
    unsure = np.full((640, 640, 3), 130, np.uint8)
    unsure[400:440, 200:320] = 60
    labels_good = "\n".join([yolo(5, 300, 300, 420, 340), yolo(4, 230, 300, 260, 340), yolo(2, 300, 270, 420, 295)])
    png = lambda img: cv2.imencode(".png", img)[1].tobytes()  # noqa: E731
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("data.yaml", "train: ../train/images\nnc: 9\nnames: %r\nroboflow:\n  license: CC BY 4.0\n"
                    "  url: https://universe.roboflow.com/example/uae-plates/dataset/1\n" % names)
        for copy in ("aaa", "bbb"):  # two brightness copies of one photo
            zf.writestr(f"train/images/car1_jpg.rf.{copy}.png", png(good))
            zf.writestr(f"train/labels/car1_jpg.rf.{copy}.txt", labels_good)
        zf.writestr("valid/images/car2_jpg.rf.ccc.png", png(unsure))
        zf.writestr("valid/labels/car2_jpg.rf.ccc.txt", yolo(5, 200, 400, 320, 440))
        zf.writestr("test/images/car3_jpg.rf.ddd.png", png(unsure))
        zf.writestr("test/labels/car3_jpg.rf.ddd.txt", yolo(7, 10, 10, 100, 40))  # only "Sharjah"
    return path


def wait_import(t):
    import time
    for _ in range(200):
        if t.importing["state"] != "running":
            return t.importing
        time.sleep(0.05)
    raise AssertionError("import didn't finish")


def test_roboflow_roles_and_grouping():
    from app import roboflow
    assert [roboflow.class_role(n) for n in NAMES] == [
        "AUH", "AJM", "DXB", "FUJ", "code", "number", "RAK", "SHJ", "UAQ"]
    assert roboflow.source_key("train/images/IMG_12_jpg.rf.9f8e.jpg") == "IMG_12_jpg"
    roles = [roboflow.class_role(n) for n in NAMES]
    text = "\n".join([yolo(5, 100, 100, 200, 130), yolo(4, 60, 100, 85, 130), yolo(2, 100, 80, 200, 98),
                      yolo(5, 450, 500, 560, 530), yolo(4, 410, 500, 435, 530), yolo(7, 450, 480, 560, 498)])
    plates = roboflow.group_plates(roboflow.parse_labels(text, roles, 640, 640))
    assert [(p.emirate, round(p.code.x1)) for p in plates] == [("DXB", 60), ("SHJ", 410)]


def test_roboflow_import(proc, tmp_path):
    from app.training import Training
    t = Training(proc)
    st = t.start_import(roboflow_zip(tmp_path / "ds.zip"))
    assert st["photos"] == 3 and st["copies"] == 1
    st = wait_import(t)
    assert (st["state"], st["added"], st["check"], st["no_plate"]) == ("done", 1, 1, 1)
    assert not (tmp_path / "ds.zip").exists()  # the upload is deleted once read
    rows = [r for r in t.rows() if r["source"] == "roboflow"]
    assert [(r["emirate"], r["code"], r["number"]) for r in rows] == [("DXB", "A", "12345")]
    (check,) = t.to_check()
    assert check["number"] == "" and len(t.rows()) == 1  # a guess is left for you to type
    t.confirm(check["id"], "SHJ", "2", "12346")
    assert len(t.rows()) == 2 and t.summary()["imported"] == 2 and t.summary()["to_check"] == 0
    with pytest.raises(KeyError):
        t.confirm(check["id"], "SHJ", "2", "12346")
    z = zipfile.ZipFile(io.BytesIO(t.dataset_zip()))
    assert "universe.roboflow.com/example" in z.read("ATTRIBUTION.txt").decode()

    again = t.start_import(roboflow_zip(tmp_path / "ds.zip"))
    assert again["photos"] == 0 and again["already"] == 3
    wait_import(t)
    assert t.remove_imported() == 2 and t.rows() == []


def test_roboflow_zip_without_plate_text_is_refused(proc, tmp_path):
    from app.training import Training
    t = Training(proc)
    with pytest.raises(ValueError, match="only whole plates"):
        t.start_import(roboflow_zip(tmp_path / "p.zip", names=["plate"]))
    (tmp_path / "x.zip").write_bytes(b"not a zip")
    with pytest.raises(ValueError, match="Not a zip"):
        t.start_import(tmp_path / "x.zip")


async def test_roboflow_import_upload(proc, client, tmp_path):
    import asyncio
    import aiohttp
    form = aiohttp.FormData()
    form.add_field("zip", roboflow_zip(tmp_path / "up.zip").read_bytes(), filename="UAE.v3.yolov8.zip",
                   content_type="application/zip")
    r = await client.post("/api/training/roboflow", data=form)
    assert r.status == 200 and (await r.json())["photos"] == 3
    for _ in range(100):
        s = await (await client.get("/api/training")).json()
        if s["importing"]["state"] != "running":
            break
        await asyncio.sleep(0.05)
    assert s["imported"] == 1 and s["to_check"] == 1
    (c,) = await (await client.get("/api/training/check")).json()
    bad = await client.post(f"/api/training/check/{c['id']}", json={"emirate": "DXB", "code": "A", "number": "0"})
    assert bad.status == 400
    ok = await client.post(f"/api/training/check/{c['id']}", json={"emirate": "DXB", "code": "B", "number": "12346"})
    assert ok.status == 200
    removed = await (await client.delete("/api/training/roboflow")).json()
    assert removed["removed"] == 2


async def test_roboflow_import_in_pieces(proc, client, tmp_path):
    """Home Assistant's ingress refuses large uploads, so the panel sends pieces."""
    import asyncio
    data = roboflow_zip(tmp_path / "pieces.zip").read_bytes()
    up = "0123456789abcdef0123"
    pieces = [data[i:i + 1000] for i in range(0, len(data), 1000)]
    offset = 0
    for i, piece in enumerate(pieces):
        r = await client.post(f"/api/training/roboflow/part?upload={up}&offset={offset}", data=piece)
        assert r.status == 200
        offset = (await r.json())["received"]
        if i == 1:  # a piece sent twice (a retry) is not added twice
            again = await client.post(f"/api/training/roboflow/part?upload={up}&offset={offset - len(piece)}",
                                      data=piece)
            assert (await again.json())["received"] == offset
    assert offset == len(data)
    gap = await client.post(f"/api/training/roboflow/part?upload={up}&offset={offset + 5}", data=b"x")
    assert gap.status == 409 and (await gap.json())["received"] == offset
    bad = await client.post("/api/training/roboflow/part?upload=../../etc&offset=0", data=b"x")
    assert bad.status == 400
    done = await client.post("/api/training/roboflow/done", json={"upload": up})
    assert done.status == 200 and (await done.json())["photos"] == 3
    for _ in range(100):
        s = await (await client.get("/api/training")).json()
        if s["importing"]["state"] != "running":
            break
        await asyncio.sleep(0.05)
    assert s["imported"] == 1 and s["to_check"] == 1
    gone = await client.post("/api/training/roboflow/done", json={"upload": up})
    assert gone.status == 400 and "expired" in (await gone.json())["error"]
