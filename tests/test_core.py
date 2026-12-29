import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "uae_lpr"))

from app.config import DEFAULTS, Settings  # noqa: E402
from app.emirate import (  # noqa: E402
    EmirateClassifier, plate_features, red_mark, red_mark_emirate, red_marks)
from app.learning import ConfusionModel, Knowledge, KnownPlate, align  # noqa: E402
from app.processor import Processor  # noqa: E402
from app.recognizer import RawRead  # noqa: E402
from app.storage import Storage  # noqa: E402
from app.uae_plates import Plate, parse_key, parse_ocr  # noqa: E402


# ------------------------------------------------------------------ grammar
@pytest.mark.parametrize("raw,code,number", [
    ("A12345", "A", "12345"),
    ("BB1234", "BB", "1234"),
    ("A812345", "AB", "12345"),  # 8->B in the code slot
    ("D1Z34S", "D", "12345"),   # Z->2 and S->5 in the number slot
    ("A1234S", "A", "12345"),   # S->5 in number slot
    ("1412345", "14", "12345"),  # Abu Dhabi category 14
    ("12345A", "A", "12345"),   # two-row plate read bottom-up
])
def test_parse_ocr_top_candidate(raw, code, number):
    top = parse_ocr(raw, 0.9)[0]
    assert (top.plate.code, top.plate.number) == (code, number)


def test_numeric_code_hints():
    top = parse_ocr("312345")[0]
    assert top.plate.code == "3" and top.emirate_hints == {"AUH", "SHJ"}
    assert parse_ocr("2112345")[0].emirate_hints == {"AUH"}
    assert parse_ocr("AB1234")[0].emirate_hints == {"DXB"}


def test_digits_only_read_keeps_number_whole():
    # Real Dubai frames: generic OCR drops the code under the logo and returns
    # just "31642". That must not become "Abu Dhabi 3 1642".
    top = parse_ocr("31642", 0.95)[0]
    assert (top.plate.code, top.plate.number) == ("", "31642")
    # A code the recogniser recovered separately is kept as such.
    top = parse_ocr("5 4410", 0.95)[0]
    assert (top.plate.code, top.plate.number) == ("5", "4410")


def test_missing_code_matches_registered_plate():
    k = Knowledge()
    k.add_known(KnownPlate(Plate("K", "31642", "DXB"), "Car 1", "user"))
    k.add_known(KnownPlate(Plate("G", "57390", "DXB"), "Car 2", "user"))
    assert k.match_known("31642").known.name == "Car 1"
    assert k.match_known("857390").known.name == "Car 2"  # G misread as 8


def test_parse_rejects_garbage():
    assert parse_ocr("") == []
    assert parse_ocr("ABCDEFGHIJ") == []
    assert all(not c.plate.number.startswith("0") for c in parse_ocr("A01234"))


@pytest.mark.parametrize("text,key", [
    ("DXB A 12345", "DXB A 12345"),
    ("Dubai A12345", "DXB A 12345"),
    ("Abu Dhabi 14 1234", "AUH 14 1234"),
    ("A 12345", "UNK A 12345"),
    ("SHJ-3-555", "SHJ 3 555"),
])
def test_parse_key(text, key):
    assert parse_key(text).key == key


# ----------------------------------------------------------------- learning
def test_align_and_confusion_learning():
    assert ("8", "B") in align("8I2345", "B12345")
    cm = ConfusionModel()
    before = cm.sub_cost("8", "B")
    for _ in range(5):
        cm.learn("8I2345", "B12345")
    assert cm.sub_cost("8", "B") < before
    assert cm.distance("8I2345", "B12345") < 1.0


def test_known_plate_fuzzy_match_and_ambiguity():
    k = Knowledge(max_distance=1.0)
    k.add_known(KnownPlate(Plate("A", "12345", "DXB"), "My car", "user"))
    m = k.match_known("A12346")  # one wrong digit
    assert m and m.known.name == "My car" and m.via == "fuzzy"
    assert k.match_known("Q98765") is None
    # Two plates one character apart: refuse to guess.
    k.add_known(KnownPlate(Plate("A", "12348", "DXB"), "Other", "user"))  # 6~5 and 6~8
    assert k.match_known("A12346") is None
    assert k.match_known("A12345").via == "exact"


def test_emirate_classifier_learns_colours():
    rng = np.random.default_rng(0)

    def plate(top_bgr):
        img = np.full((40, 160, 3), 245, np.uint8)
        img[:10] = top_bgr  # coloured top band
        img = img.astype(np.int16) + rng.integers(-8, 8, img.shape)
        return np.clip(img, 0, 255).astype(np.uint8)

    clf = EmirateClassifier(k=5)
    for _ in range(6):
        clf.add(plate_features(plate((0, 120, 255))), "SHJ")       # orange band
        clf.add(plate_features(plate((40, 40, 200))), "AUH")       # red-ish band
        clf.add(plate_features(plate((245, 245, 245))), "DXB")     # plain
    # Numeric code 3 -> AUH or SHJ: visual decides.
    em, conf = clf.predict(plate_features(plate((0, 120, 255))), {"AUH", "SHJ"})
    assert em == "SHJ" and conf > 0.6
    em, _ = clf.predict(plate_features(plate((40, 40, 200))), {"AUH", "SHJ"})
    assert em == "AUH"
    # Two-letter code is only ever Dubai.
    assert clf.predict(None, {"DXB"}) == ("DXB", 1.0)


# ------------------------------------------------------------ device choice
def test_provider_plans():
    from app.recognizer import provider_plans
    ov = ["OpenVINOExecutionProvider", "CPUExecutionProvider"]
    names = lambda plans: [p[0] for p in plans]  # noqa: E731
    assert names(provider_plans("auto", ov, gpu_present=True)) == ["openvino-gpu", "openvino-gpu-fp32", "openvino-cpu+gpu", "openvino-cpu", "cpu"]
    assert names(provider_plans("auto", ov, gpu_present=False)) == ["openvino-cpu", "cpu"]
    assert names(provider_plans("intel_gpu", ov, gpu_present=False)) == ["openvino-gpu", "openvino-gpu-fp32", "openvino-cpu+gpu", "openvino-cpu", "cpu"]
    assert names(provider_plans("cpu", ov, gpu_present=True)) == ["cpu"]
    assert provider_plans("cpu", ov, True)[0][1] == ["CPUExecutionProvider"]  # not OpenVINO
    # No OpenVINO build (e.g. Raspberry Pi): always plain CPU.
    assert names(provider_plans("intel_gpu", ["CPUExecutionProvider"], gpu_present=True)) == ["cpu"]
    gpu = provider_plans("auto", ov, True, cache_dir="/data/c")[0][1]
    assert gpu[0] == ("OpenVINOExecutionProvider", {"device_type": "GPU", "cache_dir": "/data/c"})
    plans = provider_plans("auto", ov, True, cache_dir="/data/c")
    assert plans[1][1][0][1]["precision"] == "FP32"
    split = plans[2]  # detector on CPU, OCR on GPU
    assert split[1][0][1]["device_type"] == "CPU" and split[2][0][1]["device_type"] == "GPU"


# ----------------------------------------------------------------- pipeline
class StubRecognizer:
    model_name = "stub"

    def __init__(self):
        self.queue = []
        self.crop = None
        self.second = None  # the built-in model's read (None: no trained model in use)

    def second_opinion(self, crop):
        return self.second

    def recognize(self, image, roi=None, roi_is_plate=False):
        item = self.queue.pop(0)
        if item is None:  # detector found no plate
            return []
        text, conf = item[:2]
        region, rconf = item[2:4] if len(item) > 2 else (None, 0.0)
        box = item[4] if len(item) > 4 else None  # where the plate is in the picture
        crop = self.crop if self.crop is not None else np.full((40, 160, 3), 240, np.uint8)
        return [RawRead(text, conf, [conf] * len(text), 0.9, crop, crop, region, rconf, box)]


@pytest.fixture
def pipeline(tmp_path):
    settings = Settings(raw=dict(DEFAULTS, min_frame_interval=0), data_dir=tmp_path)
    storage = Storage(tmp_path)
    knowledge = Knowledge()
    clf = EmirateClassifier()
    storage.load_into(knowledge, clf, [{"plate": "DXB A 12345", "name": "My car"}])
    rec = StubRecognizer()
    proc = Processor(settings, storage, knowledge, clf, rec)
    published = []
    proc.publishers.append(lambda result, crop: published.append(result))
    return proc, rec, published


IMG = np.zeros((720, 1280, 3), np.uint8)


def test_known_plate_published_on_first_frame(pipeline):
    proc, rec, published = pipeline
    rec.queue = [("A12345", 0.8)]
    proc.add_image("ev1", "gate", "car", IMG, (100, 100, 500, 400))
    assert len(published) == 1
    r = published[0]
    assert (r["emirate"], r["code"], r["number"]) == ("DXB", "A", "12345")
    assert r["known"] and r["name"] == "My car" and r["match"] == "exact"


def test_near_miss_plate_is_never_trusted(pipeline):
    # SECURITY: a plate one similar character away from a trusted one must not
    # get known=true (it would open the gate).
    proc, rec, published = pipeline
    rec.queue = [("A12346", 0.95)]
    proc.add_image("evx", "gate", "car", IMG)
    r = published[-1]
    assert r["match"] == "fuzzy" and r["seen_before"] and not r["known"]
    events = []
    proc.publishers.append(lambda res, crop: events.append(res))
    # Also with a different code letter and the same number.
    rec.queue = [("B12345", 0.95)] * 3
    for _ in range(3):
        proc.add_image("evy", "gate", "car", IMG)
    assert not any(e["known"] for e in events)


def test_missing_code_with_exact_number_is_trusted(pipeline):
    # Dubai plates: the OCR often reads only the number. Exact number + no code = trusted.
    proc, rec, published = pipeline
    rec.queue = [("12345", 0.95)]
    proc.add_image("evz", "gate", "car", IMG)
    r = published[-1]
    assert r["known"] and r["key"] == "DXB A 12345"
    assert r["match"] == "number"  # shown as "number match", not "fuzzy"


def test_unknown_plate_needs_votes_then_learns(pipeline):
    proc, rec, published = pipeline
    rec.queue = [("C55I23", 0.7), ("C55123", 0.8), ("C55123", 0.85)]
    for _ in range(3):
        proc.add_image("ev2", "gate", "car", IMG, (100, 100, 500, 400))
    assert len(published) == 1
    r = published[0]
    assert (r["code"], r["number"], r["known"], r["seen_before"]) == ("C", "55123", False, False)
    proc.end_event("ev2")

    # User fixes the emirate in the UI -> becomes a learned plate + emirate sample.
    proc.correct(r["read_id"], Plate("C", "55123", "AJM"))
    assert proc.storage.get_read(r["read_id"])["status"] == "corrected"
    assert proc.classifier.counts() == {"AJM": 1}

    # Next visit: a misread snaps to the learned plate with the right emirate.
    rec.queue = [("C55128", 0.8)]
    proc.add_image("ev3", "gate", "car", IMG, (100, 100, 500, 400))
    r2 = published[-1]
    assert (r2["emirate"], r2["number"], r2["seen_before"], r2["known"]) == ("AJM", "55123", True, False)


def test_correction_creates_alias_for_exact_misread(pipeline):
    proc, rec, published = pipeline
    rec.queue = [("X9Z77", 0.9)] * 3
    for _ in range(3):
        proc.add_image("ev4", "drive", "car", IMG)
    proc.end_event("ev4")
    read_id = published[-1]["read_id"]
    proc.correct(read_id, Plate("K", "9277", "RAK"), remember=True, name="Visitor")
    assert proc.knowledge.lookup_alias("X9Z77") == Plate("K", "9277", "RAK")
    rec.queue = [("X9Z77", 0.9)]
    proc.add_image("ev5", "drive", "car", IMG)
    r = published[-1]
    assert (r["key"], r["known"], r["name"]) == ("RAK K 9277", True, "Visitor")


def test_custom_model_emirate_is_used_within_grammar(pipeline):
    proc, rec, published = pipeline
    # Numeric code 3 -> AUH or SHJ; the custom model says SHJ on every frame.
    rec.queue = [("377120", 0.9, "SHJ", 0.9)] * 3
    for _ in range(3):
        proc.add_image("ev10", "gate", "car", IMG)
    r = published[-1]
    assert (r["key"], r["emirate_source"]) == ("SHJ 3 77120", "ocr-model")
    # A model emirate the grammar rules out (letter code can't be Sharjah) is ignored.
    rec.queue = [("A55555", 0.9, "SHJ", 0.95)] * 3
    for _ in range(3):
        proc.add_image("ev11", "gate", "car", IMG)
    assert published[-1]["emirate"] != "SHJ"


def test_frigate_text_contributes(pipeline):
    proc, rec, published = pipeline
    proc.add_frigate_text("ev6", "gate", "car", "A 12345", 0.9)
    assert published and published[-1]["ocr_source"] == "frigate"


def test_low_confidence_kept_for_review_not_published(pipeline):
    proc, rec, published = pipeline
    rec.queue = [("Q7", 0.2)]
    proc.add_image("ev7", "gate", "car", IMG)
    proc.end_event("ev7")
    assert not published
    rows = proc.storage.list_reads(status="review")
    assert rows and rows[0]["event_id"] == "ev7"


def test_fix_to_another_car_is_not_learned_as_a_misread(pipeline):
    # Another car (K 31642) arrived, but your car's plate (A 12345, parked in the
    # picture) was read. Fixing the read must not teach "A12345 means K 31642".
    proc, rec, published = pipeline
    rec.queue = [("A12345", 0.9)]
    proc.add_image("v1", "gate", "car", IMG, (100, 100, 500, 400))
    proc.end_event("v1")
    proc.correct(published[-1]["read_id"], Plate("K", "31642", "DXB"))
    assert proc.knowledge.lookup_alias("A12345") is None
    assert proc.storage._query("SELECT * FROM aliases") == []
    assert proc.knowledge.confusion.totals.get("A", 0) == 0
    rec.queue = [("A12345", 0.9)]
    proc.add_image("v2", "gate", "car", IMG, (100, 100, 500, 400))
    assert (published[-1]["number"], published[-1]["code"], published[-1]["match"]) == \
        ("12345", "A", "exact")


def test_wrong_alias_saved_before_is_forgotten(tmp_path):
    st = Storage(tmp_path)
    st.save_alias("A12345", Plate("K", "31642", "DXB"))  # saved by an older version
    st.save_alias("X9Z77", Plate("K", "9277", "RAK"))  # a real misread: kept
    for a, b in align("A12345", "K31642"):
        st.add_confusion(a, b)
    k = Knowledge()
    st.load_into(k, EmirateClassifier(), [{"plate": "DXB A 12345", "name": "My car"}])
    assert k.lookup_alias("A12345") is None and k.lookup_alias("X9Z77").number == "9277"
    assert [r["raw"] for r in st._query("SELECT raw FROM aliases")] == ["X9Z77"]
    assert sum(r["count"] for r in st._query("SELECT count FROM confusions")) == 0
    m = k.match_known("A12345")
    assert m.via == "exact" and m.known.plate.number == "12345"


def test_exact_read_of_a_known_car_beats_an_alias():
    k = Knowledge()
    k.add_known(KnownPlate(Plate("A", "12345", "DXB"), "My car", "config"))
    k.add_alias("A12345", Plate("K", "31642", "DXB"))
    assert k.lookup_alias("A12345") is None
    assert k.match_known("A12345").known.plate.code == "A"


def test_far_fix_keeps_alias_but_teaches_no_characters(pipeline):
    proc, rec, published = pipeline
    rec.queue = [("Q88001", 0.9)]
    proc.add_image("f1", "gate", "car", IMG, (100, 100, 500, 400))
    proc.end_event("f1")
    proc.correct(proc.storage.list_reads()[0]["id"], Plate("K", "31642", "DXB"))
    assert proc.knowledge.lookup_alias("Q88001").number == "31642"
    assert not proc.knowledge.confusion.totals


def test_parked_car_plate_is_not_read_for_another_car(pipeline):
    proc, rec, published = pipeline
    spot = (900.0, 500.0, 1000.0, 530.0)  # your car's plate, parked
    rec.queue = [("A12345", 0.9, None, 0.0, spot)]
    proc.add_image("p1", "gate", "car", IMG, (800, 300, 1200, 600))  # it parks there
    assert published[-1]["number"] == "12345"
    n = len(published)
    # Another car arrives on the left; only the parked plate is readable.
    rec.queue = [("A12345", 0.9, None, 0.0, spot)] * 2
    proc.add_image("p2", "gate", "car", IMG, (100, 100, 500, 400))
    proc.add_image("p2", "gate", "car", IMG, (60, 100, 460, 400), car_box=(100, 100, 500, 400))
    assert len(published) == n
    # The parked car itself leaves: its plate is on its own box, so it is read.
    rec.queue = [("A12345", 0.9, None, 0.0, spot)]
    proc.add_image("p3", "gate", "car", IMG, (800, 300, 1200, 600))
    assert published[-1]["event_id"] == "p3"


def test_my_cars_last_visit(pipeline):
    proc, rec, published = pipeline
    (car,) = proc.storage.list_known()
    assert car["visits"] == 0 and car["last_read"] is None and car["last_picture"] is None
    rec.queue = [("A12345", 0.8)]
    proc.add_image("ev1", "gate", "car", IMG, (100, 100, 500, 400))
    proc.end_event("ev1", ended=published[0]["timestamp"] + 60)
    (car,) = proc.storage.list_known()
    rid = published[0]["read_id"]
    assert car["visits"] == 1 and car["last_read"] == rid and car["last_picture"] == rid
    assert car["last_camera"] == "gate" and car["last_departed"] == published[0]["timestamp"] + 60


def test_clear_pictures_and_delete_reads(pipeline):
    proc, rec, published = pipeline
    st = proc.storage
    for i, text in enumerate(["A12345", "K31642", "B61473"]):  # my car, then two others
        rec.queue = [(text, 0.8)]
        proc.add_image(f"ev{i}", "gate", "car", IMG, (100, 100, 500, 400))
        proc.end_event(f"ev{i}")
    mine, verified, other = (r["read_id"] for r in published)
    proc.correct(verified, Plate("K", "31642", "DXB"))
    (st.crop_dir / "999_vehicle.jpg").write_bytes(b"orphan")
    u = st.storage_usage()
    assert (u["plate_pictures"], u["car_pictures"], u["reads"], u["verified_reads"]) == (3, 4, 3, 1)

    assert st.clear_pictures(30)["files"] == 0  # nothing that old
    res = st.clear_pictures(0)
    left = sorted(f.name for f in st.crop_dir.glob("*.jpg"))
    assert left == [f"{mine}_vehicle.jpg", f"{verified}_plate.jpg"]  # my car's latest, training data
    assert res["files"] == 5
    rows = {r["id"]: r for r in st.list_reads(limit=10)}
    assert (rows[other]["has_crop"], rows[other]["has_vehicle"]) == (0, 0)
    assert rows[verified]["has_crop"] == 1 and rows[mine]["has_vehicle"] == 1
    st.clear_pictures(0, keep_verified=False, keep_my_cars=False)
    assert list(st.crop_dir.glob("*.jpg")) == []

    # kept: the verified read, and my car's exact read (its look is learned from it)
    assert st.delete_reads(0)["reads"] == 1
    assert sorted(r["id"] for r in st.list_reads(limit=10)) == sorted([mine, verified])
    assert st.delete_reads(0, include_verified=True)["reads"] == 2
    assert st.storage_usage()["reads"] == 0


def test_purge_keeps_newest_exact_reads_of_each_plate(pipeline):
    proc, rec, published = pipeline
    st = proc.storage
    st.LOOK_SAMPLES = 2
    for i in range(4):
        rec.queue = [("A12345", 0.8)]
        proc.add_image(f"m{i}", "gate", "car", IMG)
        proc.end_event(f"m{i}")
    rec.queue = [("K31642", 0.8)]
    proc.add_image("o", "gate", "car", IMG)
    proc.end_event("o")
    ids = [r["read_id"] for r in published]
    for n, rid in enumerate(ids):
        st.update_read(rid, ts=1000.0 + n)  # all long ago, in this order
    assert st.purge(30) == 3  # the two oldest reads of my car, and the other car
    assert sorted(r["id"] for r in st.list_reads(limit=10)) == ids[2:4]


def test_gate_from_reads(pipeline):
    from app.gate import GateOpener
    proc, rec, published = pipeline
    opened = []
    g = GateOpener("cover.garage_gate", threaded=False, token="t")
    g.open = lambda: opened.append(1) or True
    g.allowed = proc.storage.gate_plates
    proc.publishers.insert(0, g)
    rec.queue = [("A12345", 0.8)]
    proc.add_image("g1", "gate", "car", IMG)
    assert opened == [] and "switched on" in g.recent[0]["reason"]  # not ticked yet
    assert proc.storage.set_open_gate("DXB A 12345", True)
    g.cooldown = 0
    rec.queue = [("A12345", 0.8)]
    proc.add_image("g2", "gate", "car", IMG)
    assert opened == [1] and published[-1]["known_key"] == "DXB A 12345"
    rec.queue = [("12345", 0.8)]  # number only, code not read: still your car
    proc.add_image("g3", "gate", "car", IMG)
    assert published[-1]["match"] == "number" and published[-1]["known_key"] == "DXB A 12345"
    assert opened == [1, 1]
    rec.queue = [("A12346", 0.8)]  # one character off: never
    proc.add_image("g4", "gate", "car", IMG)
    assert opened == [1, 1]


class FakeNotifier:
    enabled = True

    def __init__(self):
        self.calls, self.notes = [], []

    def __call__(self, result, jpeg=None):
        self.calls.append(result)

    def note(self, plate, camera, status, reason=""):
        self.notes.append((camera, status, reason))


def test_unsure_read_and_no_plate_still_reach_the_notifier(pipeline):
    proc, rec, published = pipeline
    proc.notifier = FakeNotifier()
    proc.publishers.append(proc.notifier)
    rec.queue = [("Q7", 0.2)]
    proc.add_image("ev7", "gate", "car", IMG)
    proc.end_event("ev7")
    assert not published
    (r,) = proc.notifier.calls
    assert r["unsure"] and r["final"] and r["event_id"] == "ev7"
    rec.queue = [("A12345", 0.8)]  # a published read is sent once, by the publisher hook
    proc.add_image("ev8", "gate", "car", IMG)
    proc.end_event("ev8")
    assert len(proc.notifier.calls) == 2 and not proc.notifier.calls[1].get("unsure")
    rec.queue = [None]
    proc.add_image("ev9", "gate", "car", IMG)
    proc.end_event("ev9")
    assert proc.notifier.notes == [("gate", "skipped", "a car was seen but no plate was read")]


def test_unsure_read_of_a_parked_car_is_sent_without_waiting_for_the_end(pipeline):
    # A parked car never ends its Frigate event: its unsure read must not wait for the
    # 180-second sweep. It goes out once, early; the later end adds no second message.
    proc, rec, published = pipeline
    proc.notifier = FakeNotifier()
    proc.publishers.append(proc.notifier)
    rec.queue = [("Q7", 0.2)]
    proc.add_image("evp", "gate", "car", IMG)
    started = proc.events["evp"].started
    assert proc.unsure_due(15, now=started + 5) == []
    assert proc.unsure_due(15, now=started + 16) == ["evp"]
    proc.notify_unsure("evp")
    (r,) = proc.notifier.calls
    assert r["unsure"] and r["event_id"] == "evp" and r["read_id"]
    assert "evp" in proc.events  # still open: a later frame can still be sure
    assert proc.unsure_due(15, now=started + 30) == []
    proc.notify_unsure("evp")
    read_id = r["read_id"]
    proc.end_event("evp")
    assert all(c["read_id"] == read_id for c in proc.notifier.calls)  # one stored read
    assert not published


def test_number_shared_by_two_of_your_cars_is_not_first_time_seen(pipeline):
    proc, rec, published = pipeline
    proc.knowledge.add_known(KnownPlate(Plate("B", "12345", "DXB"), "Car 2", "user"))
    rec.queue = [("12345", 0.95)] * 3
    for _ in range(3):
        proc.add_image("evn", "gate", "car", IMG)
    proc.end_event("evn")
    r = published[-1]
    assert r["possible"] and not r["first_visit"]


def test_state_survives_restart(pipeline, tmp_path):
    proc, rec, published = pipeline
    rec.queue = [("X9Z77", 0.9)] * 3
    for _ in range(3):
        proc.add_image("ev8", "drive", "car", IMG)
    proc.end_event("ev8")
    proc.correct(published[-1]["read_id"], Plate("K", "9277", "RAK"))
    k2, c2 = Knowledge(), EmirateClassifier()
    Storage(tmp_path).load_into(k2, c2, [])
    assert k2.lookup_alias("X9Z77").key == "RAK K 9277"
    assert c2.counts() == {"RAK": 1}
    assert k2.confusion.totals


# ---------------------------------------------------------------------- web
async def test_web_api(pipeline, aiohttp_client):
    from app.web import build_app

    proc, rec, published = pipeline

    async def run_in_thread(fn, *a):
        return fn(*a)

    client = await aiohttp_client(build_app(proc, run_in_thread), headers={"X-UAE-LPR": "1"})
    page = await client.get("/")
    assert "no-store" in page.headers["Cache-Control"]  # HA app must not keep an old UI
    html = await page.text()
    assert "{{VERSION}}" not in html and 'class="f-num"' in html
    # An old cached page posts corrections without a number: say "reload".
    old = await client.post("/api/reads/1/correct", json={"remember": False, "name": ""})
    assert old.status == 409 and "out of date" in await old.text()
    rec.queue = [("D4321", 0.9)] * 3
    for _ in range(3):
        proc.add_image("ev9", "gate", "car", IMG)
    proc.end_event("ev9")
    rows = await (await client.get("/api/reads?status=review")).json()
    assert rows[0]["display"].endswith("D 4321")
    rid = rows[0]["id"]
    assert (await client.get(f"/api/reads/{rid}/plate.jpg")).status == 200
    resp = await client.post(f"/api/reads/{rid}/correct",
                             json={"emirate": "FUJ", "code": "D", "number": "4321"})
    assert (await resp.json())["status"] == "corrected"
    bad = await client.post(f"/api/reads/{rid}/correct", json={"code": "D", "number": "0123"})
    assert bad.status == 400
    assert (await client.post("/api/known", json={"plate": "AUH 5 777", "name": "Guest"})).status == 200
    known = await (await client.get("/api/known")).json()
    assert {k["key"] for k in known} >= {"AUH 5 777", "DXB A 12345", "FUJ D 4321"}
    learning = await (await client.get("/api/learning")).json()
    assert learning["reviewed"] == 1 and learning["emirate_samples"] == {"FUJ": 1}
    zipped = await client.get("/api/dataset.zip")
    assert zipped.status == 200 and len(await zipped.read()) > 100
    html = await client.get("/")
    assert "UAE Plate Recognition" in await html.text()
    # Delete: the read and its pictures are gone; learning from it stays.
    assert proc.storage.crop_path(rid, "plate").exists()
    assert (await client.delete(f"/api/reads/{rid}")).status == 200
    assert not proc.storage.crop_path(rid, "plate").exists()
    assert (await client.get(f"/api/reads/{rid}/plate.jpg")).status == 404
    assert (await client.delete(f"/api/reads/{rid}")).status == 404
    assert "FUJ D 4321" in {k["key"] for k in await (await client.get("/api/known")).json()}


async def test_web_security(pipeline, aiohttp_client, monkeypatch):
    from app.web import build_app

    proc, rec, published = pipeline

    async def run_in_thread(fn, *a):
        return fn(*a)

    # CSRF: a state-changing call without the custom header is refused.
    client = await aiohttp_client(build_app(proc, run_in_thread))
    assert (await client.post("/api/known", json={"plate": "DXB Z 1"})).status == 403
    assert (await client.delete("/api/reads/1")).status == 403
    assert (await client.get("/api/known")).status == 200
    # Under the Supervisor only the ingress gateway may connect (tests come from 127.0.0.1).
    monkeypatch.setenv("SUPERVISOR_TOKEN", "x")
    client2 = await aiohttp_client(build_app(proc, run_in_thread), headers={"X-UAE-LPR": "1"})
    assert (await client2.get("/api/known")).status == 403


def test_mqtt_inputs_are_escaped():
    from app.bridge import _q, _slug
    assert _q("../../api/config") == "..%2F..%2Fapi%2Fconfig"
    assert _slug("gate/#") == "gate"
    assert "+" not in _slug("cam+1") and "/" not in _slug("a/b")



def test_camera_entity_ids_are_accepted():
    from app.bridge import camera_names
    assert camera_names(["camera.driveway", "gate", " ", None]) == {"driveway", "gate"}
    assert camera_names(None) == set()


def test_remembered_device_goes_first(tmp_path):
    from app.recognizer import prefer_remembered, remember
    plans = [("openvino-gpu", 1, 1), ("openvino-cpu+gpu", 2, 2), ("cpu", 3, 3)]
    state = tmp_path / "device.txt"
    assert prefer_remembered(plans, state, "v1|auto") == plans  # nothing saved yet
    remember(state, "v1|auto", "openvino-cpu+gpu")
    assert [p[0] for p in prefer_remembered(plans, state, "v1|auto")] == [
        "openvino-cpu+gpu", "openvino-gpu", "cpu"]
    # New add-on version or a different option: probe everything again.
    assert prefer_remembered(plans, state, "v2|auto") == plans
    assert prefer_remembered(plans, state, "v1|cpu") == plans


def test_camera_names_ignore_case():
    from app.bridge import Bridge, camera_names
    b = Bridge.__new__(Bridge)
    b.cameras = camera_names(["camera.front_gate"])
    b._camera_keys = {c.lower() for c in b.cameras}
    assert b._wanted("Front_Gate") and b._wanted("front_gate") and not b._wanted("backyard")
    b._camera_keys = set()
    assert b._wanted("anything")  # no cameras configured: all cameras


def test_frigate_text_only_read_publishes_car_image(pipeline):
    proc, rec, _ = pipeline
    images = []
    proc.publishers[:] = [lambda result, img: images.append((result, img))]
    rec.queue = [None]  # our detector misses the plate; Frigate's LPR reads it
    proc.add_image("evf", "gate", "car", IMG, (100, 100, 500, 400))
    proc.add_frigate_text("evf", "gate", "car", "12345", 0.9)
    result, img = images[-1]
    assert result["known"] and result["match"] == "number"
    assert img and img[:2] == b"\xff\xd8"  # the car picture (JPEG) instead of nothing


def test_same_number_on_two_trusted_plates_is_never_guessed(pipeline):
    # Two family cars: A 12345 ("My car", from the fixture) and B 12345 ("Car 2").
    # A read of just "12345" (code missed) must not pick either one.
    proc, rec, published = pipeline
    proc.knowledge.add_known(KnownPlate(Plate("B", "12345", "DXB"), "Car 2", "user"))
    proc.knowledge.add_alias("12345", Plate("A", "12345", "DXB"))  # learned earlier
    rec.queue = [("12345", 0.95)] * 3
    for _ in range(3):
        proc.add_image("evamb", "gate", "car", IMG)
    proc.end_event("evamb")
    r = published[-1]
    assert not r["known"] and r["match"] is None
    assert r["seen_before"] and r["code"] == ""
    assert r["name"] == "My car (A) or Car 2 (B)"
    assert {p["plate"] for p in r["possible"]} == {"Dubai A 12345", "Dubai B 12345"}

    # Full reads still resolve to the right car.
    rec.queue = [("B12345", 0.9)]
    proc.add_image("evb", "gate", "car", IMG)
    r = published[-1]
    assert r["known"] and r["name"] == "Car 2" and r["match"] == "exact"
    rec.queue = [("A12345", 0.9)]
    proc.add_image("eva", "gate", "car", IMG)
    assert published[-1]["known"] and published[-1]["name"] == "My car"


def test_near_miss_between_two_same_number_plates_is_refused():
    k = Knowledge()
    k.add_known(KnownPlate(Plate("A", "12345", "DXB"), "My car", "user"))
    k.add_known(KnownPlate(Plate("B", "12345", "DXB"), "Car 2", "user"))
    assert k.match_known("12345") is None
    assert k.match_known("62345") is None  # equally close to both
    assert k.match_known("B12345").known.name == "Car 2"


def test_learned_misread_cannot_pick_between_same_number_plates(pipeline):
    # The user corrected "62345" to B 12345 once. A later "62345" may just as well be
    # A 12345 (same number, the code is never read), so it must not be trusted.
    proc, rec, published = pipeline
    proc.knowledge.add_known(KnownPlate(Plate("B", "12345", "DXB"), "Car 2", "user"))
    proc.knowledge.add_alias("62345", Plate("B", "12345", "DXB"))
    proc.knowledge.confusion.add("6", "1", 20)  # even a strongly learned confusion
    rec.queue = [("62345", 0.9)] * 3
    for _ in range(3):
        proc.add_image("evx", "gate", "car", IMG)
    proc.end_event("evx")
    assert all(not r["known"] for r in published)
    assert proc.knowledge.match_known("62345") is None
    # With only one plate on that number, the learned misread still helps.
    proc.knowledge.remove_known("DXB A 12345")
    assert proc.knowledge.match_known("62345").known.name == "Car 2"


def test_rename_plate_keeps_trust_and_survives_restart(tmp_path):
    from app.storage import Storage
    cfg = [{"plate": "DXB A 12345", "name": "Wrong name"}]
    st = Storage(tmp_path); k = Knowledge(); st.load_into(k, EmirateClassifier(), cfg)
    settings = Settings(raw=dict(DEFAULTS), data_dir=tmp_path)
    proc = Processor(settings, st, k, EmirateClassifier(), None)
    proc._learn_read({"id": st.insert_read(camera="gate", code="B", number="777", emirate="DXB",
                      raw_text="B777", confidence=0.9)}, Plate("B", "777", "DXB"), "confirmed", False, "")
    assert proc.rename_plate("DXB A 12345", "My car")
    assert proc.rename_plate("DXB B 777", "Neighbour")
    assert not proc.rename_plate("DXB Z 1", "x")
    assert k.known["DXB A 12345"].name == "My car" and k.known["DXB A 12345"].source in ("config", "user")
    assert k.known["DXB B 777"].source == "learned"  # renaming never makes a plate trusted
    # Restart with the same (old) options: the name set in the UI wins.
    k2 = Knowledge(); Storage(tmp_path).load_into(k2, EmirateClassifier(), cfg)
    assert k2.known["DXB A 12345"].name == "My car"
    assert k2.known["DXB B 777"].name == "Neighbour" and k2.known["DXB B 777"].source == "learned"


async def test_rename_api(pipeline, aiohttp_client):
    from app.web import build_app
    proc, rec, published = pipeline

    async def run_in_thread(fn, *a):
        return fn(*a)

    client = await aiohttp_client(build_app(proc, run_in_thread), headers={"X-UAE-LPR": "1"})
    r = await client.post("/api/known/rename", json={"key": "DXB A 12345", "name": "Renamed"})
    assert r.status == 200
    names = {k["key"]: (k["name"], k["trusted"]) for k in await (await client.get("/api/known")).json()}
    assert names["DXB A 12345"] == ("Renamed", True)
    assert (await client.post("/api/known/rename", json={"key": "DXB Q 9", "name": "x"})).status == 404


# ------------------------------------------------------- plate design (red marks)
def _plate_crop(red=False, car=(60, 60, 60), logo=False):
    """A padded plate crop: car body around a white plate with black digits and,
    for Ajman / Abu Dhabi, red writing on the right."""
    img = np.full((56, 224, 3), car, np.uint8)
    img[8:48, 32:192] = (238, 240, 242)
    for x in range(70, 150, 16):
        img[16:40, x:x + 9] = (25, 25, 25)  # digits
    if red:
        img[18:36, 158:186] = (40, 40, 210)  # red writing (BGR)
    if logo:
        img[14:34, 40:58] = (44, 38, 214)  # Abu Dhabi's red logo: a compact blob
    return img


def _ajman_crop():
    img = _plate_crop()
    for x in range(152, 186, 7):  # the letters of a wide red word
        img[36:44, x:x + 5] = (40, 40, 210)
    return img


def test_red_mark_finds_red_writing_on_the_plate_only():
    assert red_mark(_plate_crop()) < 0.01
    assert red_mark(_plate_crop(red=True)) >= 0.01
    # A red car around a plain plate is not a red mark.
    assert red_mark(_plate_crop(car=(30, 30, 200))) < 0.01
    # A warm colour cast (street light) on a plain plate is not either.
    warm = np.clip(_plate_crop().astype(np.int16) * np.array([0.7, 0.9, 1.25]), 0, 255).astype(np.uint8)
    assert red_mark(warm) < 0.01
    # Grey (night, infrared) pictures have no colour.
    grey = np.repeat(_plate_crop(red=True).mean(axis=2, keepdims=True), 3, axis=2).astype(np.uint8)
    assert red_mark(grey) == 0.0


def test_red_mark_emirate_follows_the_grammar():
    letter = {"DXB", "AJM", "UAQ", "RAK", "FUJ"}
    assert red_mark_emirate([0.05, 0.04], letter) == "AJM"
    assert red_mark_emirate([0.05], {"AUH", "SHJ"}) == "AUH"
    assert red_mark_emirate([0.05], letter | {"AUH"}) is None  # code not read: can't tell
    assert red_mark_emirate([0.0, 0.0, 0.0, 0.05], letter) is None  # one stray frame
    assert red_mark_emirate([None, 0.0], letter) is None


def test_red_plate_design_sets_the_emirate(pipeline):
    proc, rec, published = pipeline
    proc.s.raw["default_emirate"] = "DXB"
    rec.crop = _plate_crop(red=True)
    rec.queue = [("B61473", 0.9)] * 3
    for _ in range(3):
        proc.add_image("ev-ajm", "gate", "car", IMG)
    r = published[-1]
    assert (r["key"], r["emirate_source"]) == ("AJM B 61473", "plate-design")
    # Number code + red logo is Abu Dhabi.
    rec.queue = [("164821", 0.9)] * 3
    for _ in range(3):
        proc.add_image("ev-auh", "gate", "car", IMG)
    assert published[-1]["emirate"] == "AUH"
    # A plain plate keeps the default emirate.
    rec.crop = _plate_crop()
    rec.queue = [("K31642", 0.9)] * 3
    for _ in range(3):
        proc.add_image("ev-dxb", "gate", "car", IMG)
    assert published[-1]["key"] == "DXB K 31642"


def test_red_shape_tells_abu_dhabi_from_ajman_without_a_code():
    assert red_marks(_plate_crop(logo=True))[1] == "logo"
    assert red_marks(_ajman_crop())[1] == "word"
    all_em = {"DXB", "AUH", "SHJ", "AJM", "UAQ", "RAK", "FUJ"}
    assert red_mark_emirate([0.05], all_em, ["logo"]) == "AUH"
    assert red_mark_emirate([0.05], all_em, ["word"]) == "AJM"
    assert red_mark_emirate([0.05], all_em, [None]) is None


def test_abu_dhabi_short_plate_with_code_missed_is_not_dubai(pipeline):
    proc, rec, published = pipeline
    proc.s.raw["default_emirate"] = "DXB"
    rec.crop = _plate_crop(logo=True)
    rec.queue = [("369", 0.9)] * 3  # the OCR missed the "50"
    for _ in range(3):
        proc.add_image("ev-ad", "gate", "car", IMG)
    r = published[-1] if published else proc.storage.list_reads(limit=1)[0]
    assert r["emirate"] == "AUH"


def test_samples_of_one_emirate_do_not_decide():
    clf = EmirateClassifier()
    for _ in range(8):
        clf.add(plate_features(_plate_crop()), "DXB")
    assert clf.visual_probs(plate_features(_plate_crop(logo=True))) == {}
    clf.add(plate_features(_plate_crop(red=True)), "AJM")
    assert clf.visual_probs(plate_features(_plate_crop()))


def test_recovered_code_split_beats_one_long_number():
    # The recogniser found the code left of Abu Dhabi's logo: "50 369", not 50369.
    top = parse_ocr("50 369", 0.95)[0].plate
    assert (top.code, top.number) == ("50", "369")
    # Without the explicit split, five digits stay one number.
    top = parse_ocr("50369", 0.95)[0].plate
    assert (top.code, top.number) == ("", "50369")


async def test_live_view_only_serves_configured_cameras(pipeline, aiohttp_client, aiohttp_server):
    from aiohttp import web as aweb

    from app.web import build_app

    jpeg = cv2.imencode(".jpg", np.zeros((20, 30, 3), np.uint8))[1].tobytes()
    asked = []

    async def config(_):
        return aweb.json_response({"cameras": {"Front_Gate": {}, "Backyard": {}}})

    async def latest(req):
        asked.append(req.path)
        return aweb.Response(body=jpeg, content_type="image/jpeg")

    async def mjpeg(req):
        asked.append(req.path)
        resp = aweb.StreamResponse(headers={"Content-Type": "multipart/x-mixed-replace; boundary=frame"})
        await resp.prepare(req)
        for _ in range(2):
            await resp.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
        return resp

    frigate = aweb.Application()
    frigate.router.add_get("/api/config", config)
    frigate.router.add_get("/api/{cam}/latest.jpg", latest)
    frigate.router.add_get("/api/{cam}", mjpeg)
    fs = await aiohttp_server(frigate)

    proc, _, _ = pipeline
    proc.s.raw.update(frigate_url=str(fs.make_url("")).rstrip("/"), cameras=["camera.front_gate"])

    async def run_in_thread(fn, *a):
        return fn(*a)
    client = await aiohttp_client(build_app(proc, run_in_thread))
    assert (await (await client.get("/api/live/cameras")).json())["cameras"] == ["Front_Gate"]
    r = await client.get("/api/live/front_gate/latest.jpg")
    assert r.status == 200 and await r.read() == jpeg
    r = await client.get("/api/live/Front_Gate/stream")
    assert r.status == 200 and r.headers["Content-Type"].startswith("multipart/x-mixed-replace")
    assert (await r.read()).count(b"--frame") == 2
    # Cameras not set up for the add-on, and anything else on Frigate, are refused.
    assert (await client.get("/api/live/Backyard/latest.jpg")).status == 404
    assert (await client.get("/api/live/..%2Fconfig/latest.jpg")).status == 404
    assert asked == ["/api/Front_Gate/latest.jpg", "/api/Front_Gate"]


# ------------------------------------------------------- car details & colour
def _car(bgr):
    car = np.full((120, 200, 3), (90, 95, 100), np.uint8)
    car[30:110, 20:180] = bgr
    car[30:60, 50:150] = (40, 45, 50)  # windscreen
    noise = np.random.default_rng(0).integers(-10, 10, car.shape)
    return np.clip(car.astype(int) + noise, 0, 255).astype(np.uint8)


def test_vehicle_colour():
    from app.vehicle import vehicle_colour
    for name, bgr in {"white": (238, 238, 240), "black": (25, 25, 28), "red": (30, 30, 200),
                      "blue": (160, 80, 20), "silver": (165, 165, 170)}.items():
        assert vehicle_colour(_car(bgr)) == name
    # Infrared (night) pictures have no colour: no guess.
    grey = np.repeat(_car((30, 30, 200)).mean(axis=2, keepdims=True), 3, axis=2).astype(np.uint8)
    assert vehicle_colour(grey) is None
    assert vehicle_colour(None) is None


def test_older_database_gets_the_new_columns(tmp_path):
    import sqlite3
    db = sqlite3.connect(tmp_path / "uae_lpr.db")
    from app.storage import SCHEMA  # the tables as the first release made them
    db.executescript(SCHEMA)
    db.execute("INSERT INTO known_plates VALUES ('DXB A 12345','DXB','A','12345','My car','user',0)")
    db.commit()
    db.close()
    st = Storage(tmp_path)
    st.set_known_details("DXB A 12345", "Toyota Land Cruiser", "white", "")
    assert st.known_details("DXB A 12345")["make_model"] == "Toyota Land Cruiser"


def test_car_details_search_and_colour_filter(pipeline):
    proc, rec, published = pipeline
    st = proc.storage
    st.set_known_details("DXB A 12345", "Toyota Land Cruiser", "white", "dad's car")
    rec.queue = [("A12345", 0.9)]
    proc.add_image("ev-a", "gate", "car", _car((238, 238, 240)), (0, 0, 200, 120))
    proc.end_event("ev-a")
    assert published[-1]["make_model"] == "Toyota Land Cruiser"
    assert published[-1]["vehicle_colour"] == "white"
    rec.queue = [("K31642", 0.9)] * 3
    for _ in range(3):
        proc.add_image("ev-k", "gate", "car", _car((30, 30, 200)), (0, 0, 200, 120))
    proc.end_event("ev-k")
    assert published[-1]["vehicle_colour"] == "red"
    plates = lambda **kw: [r["number"] for r in st.list_reads(**kw)]  # noqa: E731
    assert plates(search="cruiser") == ["12345"]
    assert plates(search="dad") == ["12345"]
    assert plates(colour="red") == ["31642"]
    assert plates(colour="white") == ["12345"]
    assert plates(search="red") == ["31642"]
    assert plates(emirate="DXB") == ["12345"]  # the other has no emirate set
    row = st.list_reads(search="cruiser")[0]
    assert (row["make_model"], row["plate_colour"], row["vehicle_colour"]) == ("Toyota Land Cruiser", "white", "white")


async def test_known_details_api(pipeline, aiohttp_client):
    from app.web import build_app
    proc, _, _ = pipeline

    async def run_in_thread(fn, *a):
        return fn(*a)
    client = await aiohttp_client(build_app(proc, run_in_thread), headers={"X-UAE-LPR": "1"})
    r = await client.post("/api/known/details", json={"key": "DXB A 12345", "name": "My car",
                                                       "make_model": "Toyota  Land Cruiser",
                                                       "colour": "White", "notes": "x" * 500})
    assert r.status == 200
    k = [x for x in await (await client.get("/api/known")).json() if x["key"] == "DXB A 12345"][0]
    assert (k["make_model"], k["colour"], len(k["notes"]), k["trusted"]) == ("Toyota Land Cruiser", "white", 200, True)
    assert (await client.post("/api/known/details", json={"key": "nope", "name": "x"})).status == 404
    assert "white" in await (await client.get("/api/colours")).json()


async def test_fix_form_saves_car_details(pipeline, aiohttp_client):
    from app.web import build_app
    proc, rec, _ = pipeline
    rec.queue = [("K31642", 0.9)] * 3
    for _ in range(3):
        proc.add_image("ev-k", "gate", "car", _car((30, 30, 200)), (0, 0, 200, 120))
    proc.end_event("ev-k")
    read_id = proc.storage.list_reads()[0]["id"]

    async def run_in_thread(fn, *a):
        return fn(*a)
    client = await aiohttp_client(build_app(proc, run_in_thread), headers={"X-UAE-LPR": "1"})
    r = await client.post(f"/api/reads/{read_id}/correct", json={
        "emirate": "AJM", "code": "K", "number": "31642", "name": "Neighbour",
        "make_model": "Kia Picanto", "colour": "Red", "notes": "parks outside"})
    assert r.status == 200
    row = proc.storage.list_reads(search="picanto")[0]
    assert (row["number"], row["make_model"], row["plate_colour"], row["notes"], row["plate_name"]) == \
        ("31642", "Kia Picanto", "red", "parks outside", "Neighbour")
    # A fix without detail fields keeps the details.
    await client.post(f"/api/reads/{read_id}/correct", json={"emirate": "AJM", "code": "K", "number": "31642"})
    assert proc.storage.list_reads(search="picanto")[0]["make_model"] == "Kia Picanto"


def test_older_reads_get_their_colour_measured(tmp_path):
    from app.vehicle import vehicle_colour
    st = Storage(tmp_path)
    ok, white = cv2.imencode(".jpg", _car((238, 238, 240)))
    grey = np.repeat(_car((30, 30, 200)).mean(axis=2, keepdims=True), 3, axis=2).astype(np.uint8)
    ok, night = cv2.imencode(".jpg", grey)
    day_id = st.insert_read(camera="gate", number="12345", vehicle_jpeg=white.tobytes())
    night_id = st.insert_read(camera="gate", number="31642", vehicle_jpeg=night.tobytes())
    st.insert_read(camera="gate", number="61473")  # no car picture
    assert st.backfill_vehicle_colours(vehicle_colour) == 1
    assert st.get_read(day_id)["vehicle_colour"] == "white"
    assert st.get_read(night_id)["vehicle_colour"] == ""  # measured once, no colour at night
    assert st.backfill_vehicle_colours(vehicle_colour) == 0


class FakeVehicleModel:
    """Stands in for MobileNetV2: the fingerprint follows the car's main colour."""
    available = True
    ms = 1.0

    def analyse(self, crop):
        rng = np.random.default_rng(int(crop.sum()) % 1000)
        f = np.zeros(1280, np.float32)
        b, g, r = crop[40:100, 30:170].reshape(-1, 3).mean(axis=0)
        f[0 if r > 150 and g > 150 else 1 if r > 150 else 2] = 10.0
        return ("SUV" if r > 150 and g > 150 else "car"), 0.8, f + rng.normal(0, 0.1, 1280).astype(np.float32)


def _with_vehicle_model(proc):
    proc.vehicle_model = FakeVehicleModel()
    return proc


def test_body_type_groups_imagenet_classes():
    from app.appearance import BODY_CLASSES, body_type
    logits = np.full(1000, -5.0, np.float32)
    logits[609] = 5.0  # jeep
    assert body_type(logits)[0] == "SUV"
    logits[609], logits[717] = -5.0, 5.0
    assert body_type(logits)[0] == "pickup"
    assert body_type(np.zeros(1000, np.float32)) == (None, 0.0)  # not a vehicle picture
    assert sum(len(v) for v in BODY_CLASSES.values()) == len({i for v in BODY_CLASSES.values() for i in v})


def test_vehicle_model_is_optional(tmp_path):
    from app.appearance import VehicleModel
    m = VehicleModel(tmp_path / "missing.onnx")
    assert not m.available and m.analyse(_car((238, 238, 240))) == (None, 0.0, None)


def test_appearance_tells_your_two_cars_with_one_number_apart(pipeline):
    proc, rec, published = pipeline
    _with_vehicle_model(proc)
    proc.knowledge.add_known(KnownPlate(Plate("B", "12345", "DXB"), "Car 2", "user"))
    vm = FakeVehicleModel()
    for i in range(3):  # pictures of each car from earlier confirmed reads
        proc.gallery.add("DXB A 12345", vm.analyse(_car((238, 238, 240 - i)))[2])
        proc.gallery.add("DXB B 12345", vm.analyse(_car((30, 30, 200 + i)))[2])
    rec.queue = [("12345", 0.95)] * 3
    for _ in range(3):
        proc.add_image("ev-red", "gate", "car", _car((30, 30, 200)), (0, 0, 200, 120))
    proc.end_event("ev-red")
    r = published[-1]
    assert (r["name"], r["code"], r["match"], r["known"]) == ("Car 2", "B", "appearance", True)
    assert r["body_type"] == "car" and r["looks_like"] == "Car 2"
    stored = proc.storage.list_reads(status="visits")[0]
    assert (stored["match_via"], stored["looks_like"]) == ("appearance", "Car 2")
    cars = {c["name"]: c["samples"] for c in proc.learning_summary()["cars_by_look"]}
    assert cars == {"My car": 3, "Car 2": 3}

    # A car that looks like neither: still not guessed.
    proc.gallery = type(proc.gallery)()
    rec.queue = [("12345", 0.95)] * 3
    for _ in range(3):
        proc.add_image("ev-x", "gate", "car", _car((30, 30, 200)), (0, 0, 200, 120))
    proc.end_event("ev-x")
    r = published[-1]
    assert not r["known"] and r["name"] == "My car (A) or Car 2 (B)"


def test_your_cars_look_is_learned_from_exact_reads(pipeline):
    proc, rec, _ = pipeline
    _with_vehicle_model(proc)
    for i in range(2):
        rec.queue = [("A12345", 0.95)]
        proc.add_image(f"ev{i}", "gate", "car", _car((238, 238, 240)), (0, 0, 200, 120))
        proc.end_event(f"ev{i}")
    assert proc.gallery.samples("DXB A 12345") == 2
    # ...and kept across restarts.
    proc2 = Processor(proc.s, proc.storage, proc.knowledge, proc.classifier, rec)
    assert proc2.gallery.samples("DXB A 12345") == 2
    assert proc.learning_summary()["cars_learned"] == 1


def test_arrival_departure_and_visits(pipeline):
    proc, rec, published = pipeline
    st = proc.storage
    rec.queue = [("A12345", 0.95)]
    proc.add_image("ev1", "gate", "car", IMG)
    started = proc.events["ev1"].started
    assert published[-1]["first_visit"] and published[-1]["visits_before"] == 0
    proc.end_event("ev1", ended=started + 600)
    read = st.list_reads()[0]
    assert read["departed"] == started + 600

    # A parked car whose event went quiet: no departure until Frigate ends it.
    rec.queue = [("A12345", 0.95)]
    proc.add_image("ev2", "gate", "car", IMG)
    assert not published[-1]["first_visit"] and published[-1]["visits_before"] == 1
    assert published[-1]["last_visit"] == started
    proc.end_event("ev2", swept=True)
    assert st.list_reads()[0]["departed"] is None
    proc.end_event("ev2", ended=started + 7200)  # Frigate's end comes later
    assert st.list_reads()[0]["departed"] == started + 7200

    proc.reject(st.list_reads()[0]["id"])
    assert len(st.list_reads(status="visits")) == 1  # "not a plate" isn't a visit
    k = [x for x in st.list_known() if x["key"] == "DXB A 12345"][0]
    assert k["visits"] == 1


def test_body_type_filter_and_search(pipeline):
    proc, rec, _ = pipeline
    _with_vehicle_model(proc)
    rec.queue = [("A12345", 0.95)]
    proc.add_image("ev-w", "gate", "car", _car((238, 238, 240)), (0, 0, 200, 120))
    proc.end_event("ev-w")
    rec.queue = [("K31642", 0.95)] * 3
    for _ in range(3):
        proc.add_image("ev-k", "gate", "car", _car((30, 30, 200)), (0, 0, 200, 120))
    proc.end_event("ev-k")
    nums = lambda **kw: [r["number"] for r in proc.storage.list_reads(**kw)]  # noqa: E731
    assert nums(body="SUV") == ["12345"]
    assert nums(body="car") == ["31642"]
    assert nums(search="suv") == ["12345"]


VEHICLE_ONNX = Path(os.environ.get("UAE_LPR_VEHICLE_MODEL", "/opt/uae_lpr/models/vehicle.onnx"))


@pytest.mark.skipif(not VEHICLE_ONNX.exists(), reason="vehicle model not downloaded")
def test_real_vehicle_model_runs():
    from app.appearance import VehicleModel
    m = VehicleModel(VEHICLE_ONNX)
    body, conf, f = m.analyse(_car((238, 238, 240)))
    assert f.shape == (1280,) and m.ms < 1000


def test_older_reads_teach_your_cars_look(pipeline):
    proc, _, _ = pipeline
    _with_vehicle_model(proc)
    st = proc.storage
    ok, jpg = cv2.imencode(".jpg", _car((238, 238, 240)))
    ids = [st.insert_read(camera="gate", emirate="DXB", code="A", number="12345", status=s,
                          vehicle_jpeg=jpg.tobytes()) for s in ("confirmed", "confirmed", "rejected")]
    st.insert_read(camera="gate", number="31642")  # no car picture
    assert proc.backfill_appearance(pause=0) == 2
    assert proc.gallery.samples("DXB A 12345") == 2
    assert st.get_read(ids[2])["body_type"] == "SUV"
    assert proc.backfill_appearance(pause=0) == 0  # done once


async def test_body_type_you_set_wins(pipeline, aiohttp_client):
    from app.web import build_app
    proc, rec, published = pipeline
    _with_vehicle_model(proc)
    rec.queue = [("A12345", 0.95)]
    proc.add_image("ev-w", "gate", "car", _car((238, 238, 240)), (0, 0, 200, 120))
    assert published[-1]["body_type"] is None  # published first: the gate doesn't wait
    assert proc.storage.list_reads()[0]["body_type"] == "SUV"  # then detected and saved
    proc.end_event("ev-w")

    async def run_in_thread(fn, *a):
        return fn(*a)
    client = await aiohttp_client(build_app(proc, run_in_thread), headers={"X-UAE-LPR": "1"})
    r = await client.post("/api/known/details", json={"key": "DXB A 12345", "name": "My car",
                                                       "make_model": "", "colour": "", "notes": "",
                                                       "body_type": "pickup"})
    assert r.status == 200
    nums = lambda **kw: [x["number"] for x in proc.storage.list_reads(**kw)]  # noqa: E731
    assert nums(body="pickup") == ["12345"] and nums(body="SUV") == []
    assert proc.storage.list_reads()[0]["plate_body"] == "pickup"
    rec.queue = [("A12345", 0.95)]
    proc.add_image("ev-w2", "gate", "car", _car((238, 238, 240)), (0, 0, 200, 120))
    assert published[-1]["body_type"] == "pickup"
    # Details saved without a body type keep it; an unknown type clears it.
    proc.storage.set_known_details("DXB A 12345", "x", "", "")
    assert proc.storage.known_details("DXB A 12345")["body_type"] == "pickup"
    await client.post("/api/known/details", json={"key": "DXB A 12345", "name": "My car", "body_type": "tank"})
    assert proc.storage.known_details("DXB A 12345")["body_type"] == ""


async def _test_image(client, img):
    ok, jpg = cv2.imencode(".jpg", img)
    from aiohttp import FormData
    fd = FormData()
    fd.add_field("image", jpg.tobytes(), filename="car.jpg", content_type="image/jpeg")
    r = await client.post("/api/test", data=fd)
    assert r.status == 200
    return await r.json()


async def test_test_image_shows_make_and_model(pipeline, aiohttp_client):
    from app.web import build_app
    proc, rec, _ = pipeline
    _with_vehicle_model(proc)
    proc.storage.set_known_details("DXB A 12345", "Toyota Land Cruiser", "white", "Family car", "SUV")
    proc.knowledge.add_known(KnownPlate(Plate("K", "31642", "DXB"), "Car 2", "user"))
    proc.storage.save_known(proc.knowledge.known["DXB K 31642"])
    proc.storage.set_known_details("DXB K 31642", "Kia Picanto", "red", "")
    vm = FakeVehicleModel()
    for i in range(3):
        proc.gallery.add("DXB A 12345", vm.analyse(_car((238, 238, 240 - i)))[2])
        proc.gallery.add("DXB K 31642", vm.analyse(_car((30, 30, 200 + i)))[2])

    async def run_in_thread(fn, *a):
        return fn(*a)
    client = await aiohttp_client(build_app(proc, run_in_thread), headers={"X-UAE-LPR": "1"})

    # Plate read: the make and model come from the plate's details.
    rec.queue = [("A12345", 0.95)]
    out = await _test_image(client, _car((238, 238, 240)))
    plate = out["plates"][0]
    assert (plate["name"], plate["make_model"], plate["plate_colour"], plate["body_type"]) == \
        ("My car", "Toyota Land Cruiser", "white", "SUV")
    car = out["car"]
    assert car["vehicle_colour"] == "white" and car["body_type"] == "SUV"
    assert car["looks_like"]["name"] == "My car"
    assert car["looks_like"]["make_model"] == "Toyota Land Cruiser"
    assert [s["name"] for s in car["similar"]] == ["My car", "Car 2"]

    # No plate read: the look still says which of your cars it is, with its make and model.
    rec.queue = [None]
    out = await _test_image(client, _car((30, 30, 200)))
    assert out["plates"] == []
    assert (out["car"]["looks_like"]["name"], out["car"]["looks_like"]["make_model"]) == ("Car 2", "Kia Picanto")
    assert "appearance" not in out["car"]  # the fingerprint itself isn't sent

    # Nothing is saved or learned by a test.
    assert proc.storage.list_reads() == [] and proc.gallery.samples("DXB A 12345") == 3


async def test_test_image_without_vehicle_model(pipeline, aiohttp_client):
    from app.web import build_app
    proc, rec, _ = pipeline

    async def run_in_thread(fn, *a):
        return fn(*a)
    client = await aiohttp_client(build_app(proc, run_in_thread), headers={"X-UAE-LPR": "1"})
    rec.queue = [("A12345", 0.95)]
    out = await _test_image(client, _car((30, 30, 200)))
    assert out["plates"][0]["name"] == "My car"
    assert out["car"]["vehicle_colour"] == "red"
    assert not out["car"]["vehicle_model"] and out["car"]["looks_like"] is None


async def test_gate_settings_api(pipeline, aiohttp_client):
    from app.gate import GateOpener
    from app.web import build_app

    proc, rec, published = pipeline
    proc.gate = GateOpener("")

    async def run_in_thread(fn, *a):
        return fn(*a)

    client = await aiohttp_client(build_app(proc, run_in_thread), headers={"X-UAE-LPR": "1"})
    assert (await (await client.get("/api/gate")).json())["enabled"] is False
    r = await client.post("/api/gate/settings", json={"entity": "sensor.porch"})
    assert r.status == 400 and "can't be opened" in await r.text()
    r = await client.post("/api/gate/settings", json={
        "entity": "cover.garage_gate", "cameras": ["driveway"], "hours": "05:00-23:30", "cooldown": 120})
    g = await r.json()
    assert g["enabled"] and g["hours"] == "05:00-23:30" and g["cameras"] == ["driveway"]
    assert proc.storage.get_setting("gate")["entity"] == "cover.garage_gate"  # kept for restarts
    r = await client.post("/api/known/gate", json={"key": "DXB A 12345", "on": True})
    assert r.status == 200 and proc.storage.gate_plates() == {"DXB A 12345"}
    r = await client.post("/api/known/gate", json={"key": "DXB K 31642", "on": True})
    assert r.status == 400  # not one of your cars
    assert (await (await client.get("/api/gate")).json())["cars"] == 1


def test_background_jobs_wait_while_a_car_is_read(pipeline):
    proc, rec, _ = pipeline
    assert not proc.busy()
    rec.queue = [None]
    proc.add_image("ev-b", "gate", "car", _car((238, 238, 240)), (0, 0, 200, 120))
    assert proc.busy()
    proc.end_event("ev-b")
    assert not proc.busy()


def _bridge(proc, **raw):
    from app.bridge import Bridge
    proc.s.raw.update(raw)
    return Bridge(proc.s, proc, {"host": "127.0.0.1", "port": 1})


def _event(eid, box=(100, 100, 300, 220), kind="update", **kw):
    after = {"id": eid, "camera": "gate", "label": "car", "box": list(box), "stationary": False}
    after.update(kw)
    return {"type": kind, "before": after, "after": after}


def test_a_new_car_is_followed_until_its_plate_is_read(pipeline):
    from app.bridge import widen_box
    proc, rec, _ = pipeline
    b = _bridge(proc, follow_car_seconds=10)
    b._on_event(_event("ev-f", kind="new"))
    assert b.jobs.get_nowait() == ("frame", "ev-f")
    b._on_event(_event("ev-f"))                    # Frigate update while the job waits: no second job
    assert b.jobs.empty()
    cam, label, roi, is_plate, _ = b.take_job("ev-f")
    assert (cam, roi, is_plate) == ("gate", [100, 100, 300, 220], False)  # Frigate's own box first
    rec.queue = [None]                              # plate too small to read yet
    proc.add_image("ev-f", cam, label, _car((238, 238, 240)), roi)
    st = proc.events["ev-f"]
    st.last_frame -= 5                              # the frame interval has passed
    assert b.follow_due() == ["ev-f"]               # no word from Frigate: take another picture
    b._enqueue_frame("ev-f")
    assert b.follow_due() == []                     # one waiting job per car
    assert b.take_job("ev-f")[2:4] == (widen_box((100, 100, 300, 220), False), False)
    rec.queue = [("A12345", 0.95)]
    proc.add_image("ev-f", cam, label, _car((238, 238, 240)), (0, 0, 200, 120))
    st.last_frame -= 5
    assert b.follow_due() == []                     # read and published: stop
    assert b.follow_due(now=st.started + 1) == []


def test_following_stops_after_the_time_and_for_parked_cars(pipeline):
    proc, rec, _ = pipeline
    b = _bridge(proc, follow_car_seconds=10)
    b._on_event(_event("ev-p", kind="new"))
    b.take_job("ev-p")
    rec.queue = [None]
    proc.add_image("ev-p", "gate", "car", _car((238, 238, 240)), (0, 0, 200, 120))
    st = proc.events["ev-p"]
    st.last_frame -= 5
    assert b.follow_due(now=st.started + 5) == ["ev-p"]
    assert b.follow_due(now=st.started + 11) == []  # past follow_car_seconds
    b._on_event(_event("ev-p", stationary=True))
    b.take_job("ev-p")
    assert b.follow_due(now=st.started + 5) == []   # parked: Frigate's updates are enough
    assert _bridge(proc, follow_car_seconds=0).follow_due() == []
    b._on_event(_event("ev-p", kind="end", end_time=1.0))
    jobs = [b.jobs.get_nowait() for _ in range(b.jobs.qsize())]
    assert jobs[-1][0] == "end"


def test_widen_box():
    from app.bridge import widen_box
    assert widen_box(None, False) is None
    assert widen_box((100, 100, 200, 200), False) == (70, 70, 230, 230)
    assert widen_box((100, 100, 140, 110), True) == (0, 50, 260, 140)  # the car around a plate


def test_number_only_read_of_two_cars_is_decided_by_look_on_the_first_frame(pipeline):
    proc, rec, published = pipeline
    _with_vehicle_model(proc)
    proc.knowledge.add_known(KnownPlate(Plate("B", "12345", "DXB"), "Car 2", "user"))
    vm = FakeVehicleModel()
    for i in range(3):
        proc.gallery.add("DXB A 12345", vm.analyse(_car((238, 238, 240 - i)))[2])
        proc.gallery.add("DXB B 12345", vm.analyse(_car((30, 30, 200 + i)))[2])
    rec.queue = [("12345", 0.95)]
    proc.add_image("ev-1f", "gate", "car", _car((30, 30, 200)), (0, 0, 200, 120))
    assert published and (published[0]["name"], published[0]["match"]) == ("Car 2", "appearance")


def test_a_far_blurry_read_waits_for_a_clear_one(pipeline):
    # Your car read in full but blurry (far away): not decided on (no gate, no message)
    # until a clear picture, or until the car's visit ends.
    proc, rec, published = pipeline
    rec.queue = [("A12345", 0.49)]
    proc.add_image("far", "gate", "car", IMG)
    assert not published
    rec.queue = [("A12345", 0.93)]
    proc.add_image("far", "gate", "car", IMG)
    assert published[-1]["known_key"] == "DXB A 12345" and not published[-1]["final"]

    rec.queue = [("A12345", 0.5)]  # never clearer (a car that stops far away)
    proc.add_image("stays", "gate", "car", IMG)
    assert len(published) == 1
    started = proc.events["stays"].started
    assert proc.unsure_due(15, now=started + 16) == ["stays"]
    proc.notify_unsure("stays")
    assert len(published) == 2 and published[-1]["known_key"] == "DXB A 12345"

    proc.s.raw["clear_read_confidence"] = 0  # off: decide on the first read
    rec.queue = [("A12345", 0.49)]
    proc.add_image("fast", "gate", "car", IMG)
    assert len(published) == 3


def test_your_plate_off_the_arriving_car_is_not_your_car(pipeline):
    # Another car arrives on the left; your car (A 12345) is parked on the right and
    # only its plate is read. It must not count as your car (no gate, no name), even
    # right after a restart when no parked spot is remembered yet.
    proc, rec, published = pipeline
    parked = (900.0, 500.0, 1000.0, 530.0)
    rec.queue = [("A12345", 0.95, None, 0.0, parked)] * 3
    for _ in range(3):
        proc.add_image("x1", "gate", "car", IMG, (100, 100, 500, 400))
    assert not [r for r in published if r.get("known")]
    proc.end_event("x1")
    assert all(not r.get("known") and r.get("name") == "" for r in published)
    row = proc.storage.list_reads()[0]
    assert row["match_via"] == "off-car" and not row["known_name"]


def test_your_plate_on_the_arriving_car_still_counts(pipeline):
    proc, rec, published = pipeline
    rec.queue = [("A12345", 0.95, None, 0.0, (250.0, 330.0, 350.0, 360.0))]
    proc.add_image("x2", "gate", "car", IMG, (100, 100, 500, 400))
    assert published[-1]["known"] and published[-1]["name"] == "My car"


def test_parked_spots_survive_a_restart(pipeline, tmp_path):
    proc, rec, published = pipeline
    spot = (900.0, 500.0, 1000.0, 530.0)
    rec.queue = [("A12345", 0.9, None, 0.0, spot)]
    proc.add_image("s1", "gate", "car", IMG, (800, 300, 1200, 600))
    proc2 = Processor(proc.s, proc.storage, proc.knowledge, proc.classifier, rec)
    assert [s.digits for s in proc2._spots["gate"]] == ["12345"]


def test_trained_model_plate_needs_the_builtin_model_to_agree(pipeline):
    # A trained model answered your plate for a picture of a grille; the built-in model
    # reads nothing there: not your car, no gate, no name.
    proc, rec, published = pipeline
    rec.second = ""
    rec.queue = [("A12345", 0.74)] * 3
    for _ in range(3):
        proc.add_image("u1", "gate", "car", IMG, (100, 100, 500, 400))
    assert not [r for r in published if r.get("known")]
    proc.end_event("u1")
    assert all(not r.get("known") and r.get("name") == "" for r in published)
    assert proc.storage.list_reads()[0]["match_via"] == "unconfirmed"


def test_trained_model_plate_confirmed_by_the_builtin_model(pipeline):
    proc, rec, published = pipeline
    rec.second = "12345"  # the built-in model reads the number (it often misses the code)
    rec.queue = [("A12345", 0.9)]
    proc.add_image("u2", "gate", "car", IMG, (100, 100, 500, 400))
    assert published[-1]["known"] and published[-1]["name"] == "My car"
    rec.second = "12845"  # one digit off: still the same plate
    rec.queue = [("A12345", 0.9)]
    proc.add_image("u3", "gate", "car", IMG, (100, 100, 500, 400))
    assert published[-1]["event_id"] == "u3" and published[-1]["known"]


def test_frigate_plate_text_formats():
    from app.bridge import frigate_plate
    assert frigate_plate({"recognized_license_plate": "A12345",
                          "recognized_license_plate_score": 0.91}) == ("A12345", 0.91)
    assert frigate_plate({"recognized_license_plate": ["A12345", 0.87]}) == ("A12345", 0.87)
    assert frigate_plate({"recognized_license_plate": ["A12345"]}) == ("A12345", 0.8)
    assert frigate_plate({"recognized_license_plate": None}) == ("", 0.0)
    assert frigate_plate({"recognized_license_plate": [None, None]})[0] == ""
    assert frigate_plate({}) == ("", 0.0)


def test_frigate_018_plate_list_still_reads_the_car(pipeline):
    # Frigate 0.18 sends recognized_license_plate as [text, score]: the car must still be
    # followed (the error used to stop the whole update), and the text used.
    proc, rec, published = pipeline
    b = _bridge(proc, follow_car_seconds=10, use_frigate_lpr_text=True)
    b._on_event(_event("ev-l", kind="new", recognized_license_plate=["A12345", 0.9]))
    assert b.jobs.get_nowait() == ("frame", "ev-l")
    assert "A12345" in proc.events["ev-l"].frigate_texts


# ------------------------------------------------------------------ guest passes
def test_guest_pass_is_trusted_only_while_valid(pipeline):
    import time as _t
    proc, rec, published = pipeline
    now = _t.time()
    g = proc.guests.add(Plate("K", "31642", "DXB"), "Driver", now - 60, now + 3600)
    assert g["status"] == "active" and g["opens_gate"]
    rec.queue = [("K31642", 0.95)]
    proc.add_image("g1", "gate", "car", IMG, (100, 100, 500, 400))
    r = published[-1]
    assert r["known"] and r["guest"] and r["name"] == "Driver" and r["guest_until"] == g["until"]
    assert r["known_key"] in proc.guests.gate_keys()
    # The pass ends: an ordinary plate again (seen before, never trusted).
    proc.storage._exec("UPDATE guest_passes SET until=? WHERE id=?", (now - 1, g["id"]))
    proc.guests.sync(force=True)
    rec.queue = [("K31642", 0.95)]
    proc.add_image("g2", "gate", "car", IMG, (100, 100, 500, 400))
    assert not published[-1]["known"] and not published[-1]["guest"]
    assert published[-1]["seen_before"] and proc.guests.gate_keys() == set()


def test_guest_pass_not_started_yet_and_removed(pipeline):
    import time as _t
    proc, rec, published = pipeline
    now = _t.time()
    g = proc.guests.add(Plate("K", "31642", "DXB"), "Tomorrow", now + 86400, now + 2 * 86400)
    assert g["status"] == "upcoming" and proc.guests.gate_keys() == set()
    rec.queue = [("K31642", 0.95)] * 3
    for _ in range(3):
        proc.add_image("g3", "gate", "car", IMG, (100, 100, 500, 400))
    assert not [r for r in published if r.get("known")]
    g2 = proc.guests.add(Plate("B", "61473", "DXB"), "", now - 10, now + 60, opens_gate=False)
    assert g2["key"] not in proc.guests.gate_keys()
    assert proc.guests.remove(g2["id"]) and not proc.guests.remove(g2["id"])


def test_guest_pass_rules():
    import time as _t
    from app.guests import GuestPasses
    from app.storage import Storage as _S
    import tempfile
    k = Knowledge()
    k.add_known(KnownPlate(Plate("K", "31642", "SHJ"), "", "learned"))
    gp = GuestPasses(_S(tempfile.mkdtemp()), k)
    now = _t.time()
    with pytest.raises(ValueError):
        gp.add(Plate("K", "31642"), "x", now, now - 5)          # ends before it starts
    with pytest.raises(ValueError):
        gp.add(Plate("K", "31642"), "x", now - 100, now - 50)   # already over
    g = gp.add(Plate("K", "31642"), "Visitor", now - 5, now + 60)  # emirate taken from the plate seen
    assert g["emirate"] == "SHJ" and k.known["SHJ K 31642"].source == "guest"
    gp.storage.delete_guest(g["id"])
    gp.sync(force=True)
    assert k.known["SHJ K 31642"].source == "learned"  # back to what it was


def test_guest_notified_as_others():
    from app.notify import format_message, wanted
    r = {"display": "Dubai K 31642", "name": "Driver", "known": True, "guest": True,
         "guest_until": 1_900_000_000, "camera": "gate", "timestamp": 1_800_000_000}
    assert wanted(r, "others") and not wanted(r, "mine")
    title, msg = format_message(r)
    assert "Driver" in title and "Guest pass, valid until" in msg and "Your car" not in msg


# --------------------------------------------------------------- health watchdog
class _Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


class _FakeFrigate:
    base = "http://frigate:5000"

    def __init__(self):
        self.up = True

    def cameras(self):
        if not self.up:
            raise OSError("connection refused")
        return ["driveway"]


class _FakeBridge:
    def __init__(self):
        self.connected = True
        self.last_event = 0.0
        self.frigate = _FakeFrigate()


class _FakeNotifier:
    enabled = True

    def __init__(self):
        self.sent = []

    def send(self, title, body, image=None):
        self.sent.append((title, body))
        return True


def _watchdog(quiet_hours=24):
    from app.health import ErrorCounter, Watchdog
    clock, bridge, notifier = _Clock(), _FakeBridge(), _FakeNotifier()
    errors = ErrorCounter(clock=clock)
    dog = Watchdog(bridge, notifier, errors, quiet_hours=quiet_hours, clock=clock)
    return dog, clock, bridge, notifier, errors


def test_watchdog_mqtt_alerts_after_grace_and_recovers():
    dog, clock, bridge, notifier, _ = _watchdog()
    assert dog.tick() == [] and dog.status()["ok"]
    bridge.connected = False
    clock.t += 60
    assert dog.tick() == []  # a short reconnect is not reported
    clock.t += 5 * 60
    sent = dog.tick()
    assert [s[0] for s in sent] == ["mqtt"] and "MQTT" in notifier.sent[-1][0]
    clock.t += 60
    assert dog.tick() == []  # not repeated every minute
    clock.t += 6 * 3600
    assert [s[0] for s in dog.tick()] == ["mqtt"]  # reminder after 6 hours
    bridge.connected = True
    clock.t += 60
    sent = dog.tick()
    assert sent and "recovered" in sent[0][1] and dog.status()["checks"]["mqtt"]["ok"]


def test_watchdog_frigate_needs_two_failures():
    dog, clock, bridge, notifier, _ = _watchdog()
    dog.tick()
    bridge.frigate.up = False
    clock.t += 5 * 60
    assert dog.tick() == []  # one failure could be a restart
    clock.t += 5 * 60
    sent = dog.tick()
    assert [s[0] for s in sent] == ["frigate"] and "frigate:5000" in sent[0][2]
    bridge.frigate.up = True
    clock.t += 5 * 60
    assert "recovered" in dog.tick()[0][1]


def test_watchdog_quiet_hours():
    dog, clock, bridge, notifier, _ = _watchdog(quiet_hours=2)
    clock.t += 3600
    bridge.last_event = clock.t
    assert dog.tick() == []
    clock.t += 3 * 3600
    bridge.frigate.up = True
    sent = dog.tick()
    assert [s[0] for s in sent] == ["quiet"]
    bridge.last_event = clock.t
    clock.t += 60
    assert "recovered" in dog.tick()[0][1]
    off, c2, b2, n2, _ = _watchdog(quiet_hours=0)
    c2.t += 100 * 3600
    assert off.tick() == []


def test_watchdog_counts_errors():
    import logging
    dog, clock, bridge, notifier, errors = _watchdog()
    lg = logging.getLogger("uae_lpr.test_health")
    lg.addHandler(errors)
    try:
        for _ in range(4):
            lg.error("Reading failed\nTraceback...")
        assert dog.tick() == []
        lg.error("Reading failed again")
        sent = dog.tick()
        assert [s[0] for s in sent] == ["errors"] and "Reading failed again" in sent[0][2]
        assert "Traceback" not in sent[0][2]
        clock.t += 11 * 60
        assert "recovered" in dog.tick()[0][1]
    finally:
        lg.removeHandler(errors)


def test_watchdog_without_notifications_only_logs():
    from app.health import Watchdog
    bridge = _FakeBridge()
    bridge.connected = False
    clock = _Clock()
    dog = Watchdog(bridge, None, None, clock=clock)
    clock.t += 10 * 60
    dog.tick()
    clock.t += 60
    dog.tick()
    st = dog.status()
    assert not st["ok"] and not st["checks"]["mqtt"]["ok"]


# ------------------------------------------------------------------ sharing a read
def test_share_text_has_car_details():
    from app.share import share_text
    r = {"code": "A", "number": "12345", "emirate": "DXB", "plate_name": "My car", "make_model": "Toyota Camry",
         "plate_colour": "white", "body_type": "car", "notes": "Gate remote", "camera": "driveway",
         "ts": 1_800_000_000, "departed": 1_800_000_600, "confidence": 0.91, "status": "auto"}
    t = share_text(r, {"visits": 5, "first": 1_790_000_000})
    assert t.startswith("*🚗 Dubai A 12345* · My car")
    assert "Toyota Camry · white · car" in t and "📝 Gate remote" in t
    assert "Driveway" in t and "left" in t and "Seen 5 times" in t and "91% sure" in t
    t2 = share_text({**r, "status": "confirmed", "plate_name": None, "make_model": None, "notes": None},
                    {"visits": 1, "first": 1_800_000_000})
    assert "My car" not in t2 and "Seen once" in t2 and "checked" in t2 and "sure" not in t2


def test_share_image_enlarges_plate():
    from app.share import SHARE_WIDTH, share_image
    plate = np.full((30, 100, 3), 200, np.uint8)
    ok, buf = cv2.imencode(".jpg", plate)
    out = cv2.imdecode(np.frombuffer(share_image(buf.tobytes(), None, "Dubai A 12345"), np.uint8), cv2.IMREAD_COLOR)
    assert out.shape[1] > SHARE_WIDTH and out.shape[0] > 216  # enlarged, with the plate written under it
    car = np.full((60, 80, 3), 90, np.uint8)
    ok, cbuf = cv2.imencode(".jpg", car)
    only_car = cv2.imdecode(np.frombuffer(share_image(None, cbuf.tobytes()), np.uint8), cv2.IMREAD_COLOR)
    assert only_car.shape[:2] == (60, 80)
    assert share_image(None, None) is None


def test_share_through_waha_to_a_number():
    from app.notify import Notifier
    n = Notifier("", waha_url="http://waha:3000", waha_chat_ids=["971501234567@c.us"])
    calls = []
    n._waha_request = lambda path, body: (calls.append((path, body)), (201, "{}"))[1]
    assert n.share("hello", b"\xff\xd8jpeg", "+971 55 765 4321")
    path, body = calls[-1]
    assert path == "/api/sendImage" and body["chatId"] == "971557654321@c.us" and body["caption"] == "hello"
    assert n.share("hi", None) and calls[-1][1]["chatId"] == "971501234567@c.us" and calls[-1][0] == "/api/sendText"
    from app.notify import chat_id
    assert chat_id("050 123 4567") == chat_id("00971501234567") == "971501234567@c.us"
    off = Notifier("")
    assert not off.share("x", None, "0501234567") and "waha_url" in off.last_error


def test_guest_pass_edit():
    import time as _t
    import tempfile
    from app.guests import GuestPasses
    from app.storage import Storage as _S
    k = Knowledge()
    gp = GuestPasses(_S(tempfile.mkdtemp()), k)
    now = _t.time()
    g = gp.add(Plate("K", "31642", "SHJ"), "Visitor", now - 5, now + 60, opens_gate=False)
    assert "SHJ K 31642" not in gp.gate_keys()
    # rename, open the gate, extend
    g2 = gp.update(g["id"], Plate("K", "31642", "SHJ"), "Plumber", now - 5, now + 3600, True, "blue van")
    assert g2["name"] == "Plumber" and g2["notes"] == "blue van" and g2["until"] == now + 3600
    assert "SHJ K 31642" in gp.gate_keys() and k.known["SHJ K 31642"].name == "Plumber"
    # a mistyped plate fixed: the old plate is no longer trusted, the new one is
    gp.update(g["id"], Plate("K", "31643", "SHJ"), "Plumber", now - 5, now + 3600, True)
    assert k.known["SHJ K 31642"].source != "guest" and k.known["SHJ K 31643"].source == "guest"
    # an ended pass can be extended; it can't be moved to end in the past
    with pytest.raises(ValueError):
        gp.update(g["id"], Plate("K", "31643", "SHJ"), "Plumber", now - 100, now - 50, True)
    with pytest.raises(KeyError):
        gp.update(999, Plate("K", "31643", "SHJ"), "x", now, now + 60, True)


def test_guest_still_trusted_after_you_correct_her_read(pipeline):
    """A read of a guest's plate you press Correct/Fix on is saved as a learned plate: the
    guest's next visit must still be trusted (it was matched as an ordinary plate)."""
    import time as _t
    proc, rec, published = pipeline
    now = _t.time()
    rec.queue = [("K31642", 0.95)]
    proc.add_image("a0", "gate", "car", IMG, (100, 100, 500, 400))
    proc.end_event("a0")
    rid = published[-1]["read_id"]
    proc.correct(rid, Plate("K", "31642", "DXB"), name="Visitor")
    g = proc.guests.add(Plate("K", "31642"), "Guest name", now - 60, now + 3600)
    assert g["emirate"] == "DXB"
    proc.confirm(rid)  # Correct pressed while the pass is valid
    assert proc.knowledge.known[g["key"]].source == "guest"
    rec.queue = [("K31642", 0.95)]
    proc.add_image("a1", "gate", "car", IMG, (100, 100, 500, 400))
    r = published[-1]
    assert r["known"] and r["guest"] and r["name"] == "Guest name"
    assert r["known_key"] in proc.guests.gate_keys()
    # Even if the entry was replaced some other way, the pass itself decides.
    from app.learning import KnownPlate
    proc.knowledge.known[g["key"]] = KnownPlate(Plate("K", "31642", "DXB"), "Visitor", "learned")
    rec.queue = [("K31642", 0.95)]
    proc.add_image("a2", "gate", "car", IMG, (100, 100, 500, 400))
    assert published[-1]["known"] and published[-1]["guest"]
    # The pass ends: back to the learned plate, with the name you gave.
    proc.storage._exec("UPDATE guest_passes SET until=? WHERE id=?", (now - 1, g["id"]))
    proc.guests.sync(force=True)
    kp = proc.knowledge.known[g["key"]]
    assert kp.source == "learned" and kp.name == "Visitor"
    rec.queue = [("K31642", 0.95)]
    proc.add_image("a3", "gate", "car", IMG, (100, 100, 500, 400))
    assert not published[-1]["known"] and not published[-1]["guest"]


def test_guest_read_by_trained_model_is_double_checked(pipeline):
    import time as _t
    proc, rec, published = pipeline
    now = _t.time()
    proc.guests.add(Plate("K", "31642", "DXB"), "Driver", now - 60, now + 3600)
    proc.knowledge.known["DXB K 31642"] = __import__("app.learning", fromlist=["KnownPlate"]).KnownPlate(
        Plate("K", "31642", "DXB"), "Driver", "learned")  # matched as an ordinary entry
    rec.second = ""  # the built-in model sees no plate there
    rec.queue = [("K31642", 0.99)]
    proc.add_image("t1", "gate", "car", IMG, (100, 100, 500, 400))
    assert not any(r["known"] for r in published)
