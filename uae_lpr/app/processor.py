"""The recognition pipeline: frames -> votes -> UAE plate -> publish -> learn."""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .appearance import AppearanceGallery, VehicleModel, from_blob, to_blob
from .emirate import (
    FEATURE_VERSION, RED_MARK_EMIRATES, EmirateClassifier, plate_features, red_mark_emirate,
    red_marks,
)
from .learning import EventVoter, FrameRead, Knowledge, KnownPlate, Vote, align
from .recognizer import RawRead, Recognizer, encode_jpeg
from .storage import Storage
from .uae_plates import (
    EMIRATES, UNKNOWN, Candidate, Plate, emirates_for_code, normalize, parse_ocr,
)
from .vehicle import vehicle_colour

log = logging.getLogger(__name__)
TRUSTED_SOURCES = ("config", "user")
# Trusted for this read: your cars, and guests while their pass is valid (checked again
# in resolve, so a pass that just ended is never trusted).
# A fix changing more characters than this is another car's plate, not a misread.
MAX_LEARNED_EDITS = 2
# A plate seen at the same spot by another car's event in this time is a parked car.
PARKED_SECONDS = 24 * 3600


# The plate read must lie on the car Frigate follows: inside its box, widened by this
# share of its size (the box can be a moment old while the car moves).
ON_CAR_MARGIN = 0.15


def plate_on_box(plate_box, box, margin: float = ON_CAR_MARGIN) -> bool:
    x1, y1, x2, y2 = [float(v) for v in plate_box]
    bx1, by1, bx2, by2 = [float(v) for v in box]
    bw, bh = bx2 - bx1, by2 - by1
    x, y = (x1 + x2) / 2, (y1 + y2) / 2
    return bx1 - margin * bw <= x <= bx2 + margin * bw and by1 - margin * bh <= y <= by2 + margin * bh


@dataclass
class Spot:
    """Where a plate was seen in a camera's picture (fractions of the picture)."""
    digits: str
    x: float
    y: float
    event_id: str
    seen: float


@dataclass
class EventState:
    event_id: str
    camera: str
    label: str
    started: float = field(default_factory=time.time)
    last_update: float = 0.0
    last_frame: float = 0.0
    frames_analysed: int = 0
    voter: EventVoter = field(default_factory=EventVoter)
    frigate_texts: set = field(default_factory=set)
    read_id: int | None = None
    published_key: str | None = None
    vehicle_jpeg: bytes | None = None
    vehicle_colour: str | None = None
    body_type: str | None = None
    body_confidence: float = 0.0
    appearance: np.ndarray | None = None
    waited_for_clear: bool = False  # logged once: a far/blurry read held back
    parked_logged: set = field(default_factory=set)  # parked plates already logged
    off_car_logged: bool = False  # logged once: your plate read off the arriving car
    unsure_sent: bool = False  # an early "unsure read" message went out (car still there)


class Processor:
    def __init__(self, settings, storage: Storage, knowledge: Knowledge,
                 classifier: EmirateClassifier, recognizer: Recognizer | None,
                 vehicle_model: VehicleModel | None = None) -> None:
        self.s = settings
        self.storage = storage
        self.knowledge = knowledge
        self.classifier = classifier
        self.recognizer = recognizer
        self.events: dict[str, EventState] = {}
        self._spots: dict[str, list[Spot]] = {}  # camera -> plates seen, for parked cars
        self._spots_saved = 0.0
        try:  # kept across restarts: a restart must not forget where cars are parked
            for cam, items in (storage.get_setting("parked_spots", {}) or {}).items():
                self._spots[cam] = [Spot(**i) for i in items]
        except (TypeError, AttributeError):
            self._spots = {}
        self._lock = threading.RLock()
        self.publishers: list[Callable[[dict, bytes | None], None]] = []
        # Body type and appearance: one small model run per car (optional).
        self.vehicle_model = vehicle_model if vehicle_model and vehicle_model.available else None
        self.gallery = AppearanceGallery()
        from .guests import GuestPasses
        self.guests = GuestPasses(storage, knowledge)
        self.guests.sync(force=True)
        self.notifier = None  # set by main when notifications are configured
        self.health = None  # the health watchdog, set by main
        self.gate = None  # set by main when a gate is configured
        for r in storage.appearance_samples():
            self.gallery.add(Plate(r["code"] or "", r["number"] or "", r["emirate"] or UNKNOWN).key,
                             from_blob(r["appearance"]))

    # ================================================================ frames
    def frame_from_raw(self, raw: RawRead) -> FrameRead | None:
        fr = self._frame(raw.text, raw.confidence, "ocr", raw.plate_bgr)
        if fr is not None:
            fr.plate_box = raw.box
            fr.ocr_bgr = raw.ocr_bgr
        if fr and raw.region in EMIRATES:
            fr.region, fr.region_confidence = raw.region, raw.region_confidence
        return fr

    def frame_from_text(self, text: str, score: float) -> FrameRead | None:
        """A plate string read by Frigate's own LPR."""
        return self._frame(text, score, "frigate", None)

    def _frame(self, text: str, conf: float, source: str,
               plate_bgr: np.ndarray | None) -> FrameRead | None:
        raw_text = text
        text = normalize(text)
        if not text:
            return None
        cands = parse_ocr(raw_text, conf)
        alias = self.knowledge.lookup_alias(text)
        if alias is not None:
            hints = {alias.emirate} if alias.emirate != UNKNOWN else emirates_for_code(alias.code)
            cands.insert(0, Candidate(alias, min(1.0, conf * 1.3), hints, 0, "learned-alias"))
        # Try matching the raw text and the best grammar-fixed candidates.
        match = None
        for probe in [text] + [c.plate.compact for c in cands[:2]]:
            m = self.knowledge.match_known(probe)
            if m and (match is None or m.distance < match.distance):
                match = m
        # Grammar-fixed candidates can turn a digit into a code letter; the raw text
        # decides whether a code was really read.
        if match is not None and match.via != "exact" and \
                self.knowledge.code_unreadable_for(text, match.known.plate):
            match = None
        if not cands and match is None:
            return None
        features = None
        crop = None
        red, red_shape = None, None
        if plate_bgr is not None and plate_bgr.size:
            features = plate_features(plate_bgr)
            red, red_shape = red_marks(plate_bgr)
            crop = encode_jpeg(plate_bgr, 92, max_width=400)
        return FrameRead(text, conf, cands, source, crop, None, features, match, red_mark=red, red_shape=red_shape)

    def analyse_image(self, image: np.ndarray, roi=None, roi_is_plate: bool = False) -> list[FrameRead]:
        if self.recognizer is None:
            return []
        frames = []
        for raw in self.recognizer.recognize(image, roi, roi_is_plate):
            fr = self.frame_from_raw(raw)
            if fr:
                frames.append(fr)
        return frames

    # ================================================================ events
    def wants_frame(self, event_id: str) -> bool:
        with self._lock:
            st = self.events.get(event_id)
            if st is None:
                return True
            if st.frames_analysed >= int(self.s.max_frames_per_event):
                return False
            return time.time() - st.last_frame >= float(self.s.min_frame_interval)

    def frames_done(self, event_id: str) -> int:
        st = self.events.get(event_id)
        return st.frames_analysed if st else 0

    def event_state(self, event_id: str, camera: str, label: str) -> EventState:
        with self._lock:
            st = self.events.get(event_id)
            if st is None:
                st = self.events[event_id] = EventState(event_id, camera, label)
                log.info("%s [%s] %s detected, reading plates", camera, event_id, label)
            st.last_update = time.time()
            return st

    def add_frigate_text(self, event_id: str, camera: str, label: str, text: str, score: float) -> None:
        st = self.event_state(event_id, camera, label)
        key = normalize(text)
        if not key or key in st.frigate_texts:
            return
        st.frigate_texts.add(key)
        fr = self.frame_from_text(key, score)
        if fr:
            st.voter.add(fr)
            self._maybe_publish(st, final=False)

    def add_image(self, event_id: str, camera: str, label: str, image: np.ndarray,
                  roi=None, roi_is_plate=False, car_box=None) -> None:
        """``car_box`` is Frigate's latest box of this car, when ``roi`` (the area
        read) is wider than the car."""
        st = self.event_state(event_id, camera, label)
        st.last_frame = time.time()
        st.frames_analysed += 1
        t0 = time.perf_counter()
        frames = self.analyse_image(image, roi, roi_is_plate)
        log.debug("event %s frame %d: %s (%.0f ms)", event_id, st.frames_analysed,
                  [f.raw_text for f in frames], (time.perf_counter() - t0) * 1000)
        if car_box is None and roi is not None and not roi_is_plate:
            car_box = roi
        for f in frames:
            if not roi_is_plate and car_box is not None and f.plate_box is not None:
                f.on_car = plate_on_box(f.plate_box, car_box)
        frames = [f for f in frames
                  if not self._parked(st, f, image.shape, None if roi_is_plate else car_box)]
        for f in frames:
            self._confirm(f)
        # Keep a picture of the car even when no plate is found in this frame: it is
        # shown in the UI and HA when only Frigate's LPR text reads the plate.
        car = None
        if st.vehicle_jpeg is None and roi is not None:
            x1, y1, x2, y2 = [int(v) for v in roi]
            if roi_is_plate:  # Frigate's plate box: widen it to show the car around it
                w, h = x2 - x1, y2 - y1
                x1, x2, y1, y2 = x1 - 2 * w, x2 + 2 * w, y1 - 4 * h, y2 + 2 * h
            crop = image[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
            if crop.size:
                st.vehicle_jpeg = encode_jpeg(crop, 80, max_width=640)
                st.vehicle_colour = vehicle_colour(crop)
                car = crop
        if frames:
            # One vehicle per Frigate event: keep the most confident plate in the box.
            best = max(frames, key=lambda f: f.ocr_confidence)
            if car is not None and self.vehicle_model is not None and \
                    self.knowledge.number_is_ambiguous(normalize(best.raw_text)):
                # Only the number was read and several of your cars have it: their
                # look decides, so it is needed before this read can be published.
                self._analyse_vehicle(st, car)
                car = None
            st.voter.add(best)
            self._maybe_publish(st, final=False)
        if car is not None and self.vehicle_model is not None:
            # After the plate is published, so the gate and Home Assistant don't wait
            # for the body type and look (the next frames and the final read use them).
            self._analyse_vehicle(st, car)

    def _confirm(self, fr: FrameRead) -> None:
        """A read of one of your plates by a trained model: does the built-in model read
        its number in the same picture? (Not asked for other plates: it costs a read.)"""
        m = fr.match
        if m is None or fr.ocr_bgr is None \
                or self.recognizer is None or not hasattr(self.recognizer, "second_opinion"):
            return
        # Your cars, and plates with a valid guest pass (whatever entry the read matched).
        if m.known.source not in TRUSTED_SOURCES and self.guests.pass_for(m.known.plate) is None:
            return
        text = self.recognizer.second_opinion(fr.ocr_bgr)
        if text is None:
            return
        digits = "".join(c for c in normalize(text) if c.isdigit())
        number = m.known.plate.number
        fr.confirmed = bool(digits) and (number in digits or (
            len(digits) == len(number) and sum(a != b for a, b in zip(digits, number)) <= 1))
        if not fr.confirmed:
            log.info("%s read by the trained model, but the built-in model reads %r in the same "
                     "picture: not confirmed", m.known.plate.display, text)

    def _parked(self, st: EventState, fr: FrameRead, shape, car_box) -> bool:
        """The plate of a car parked in the picture, not this car's: another car's
        event saw the same plate at the same spot, and it isn't on this car (Frigate's
        box). Every plate seen is remembered for the next cars."""
        digits = "".join(c for c in normalize(fr.raw_text) if c.isdigit())
        if fr.plate_box is None or len(digits) < 3:
            return False
        h, w = shape[:2]
        x1, y1, x2, y2 = fr.plate_box
        x, y = (x1 + x2) / 2, (y1 + y2) / 2
        fx, fy, tol = x / w, y / h, max(0.015, 0.5 * (x2 - x1) / w)
        now = time.time()
        with self._lock:
            spots = self._spots.setdefault(st.camera, [])
            spots[:] = [s for s in spots if now - s.seen < PARKED_SECONDS][-200:]
            near = [s for s in spots if s.digits == digits
                    and abs(s.x - fx) < tol and abs(s.y - fy) < tol]
            for s in near:
                s.seen = now
            added = not any(s.event_id == st.event_id for s in near)
            if added:
                spots.append(Spot(digits, fx, fy, st.event_id, now))
            if added or now - self._spots_saved > 600:
                self._spots_saved = now
                try:
                    self.storage.set_setting("parked_spots", {
                        cam: [vars(s) for s in items] for cam, items in self._spots.items()})
                except Exception:  # noqa: BLE001
                    log.debug("could not save parked spots", exc_info=True)
        if not any(s.event_id != st.event_id for s in near) or car_box is None:
            return False
        bx1, by1, bx2, by2 = [float(v) for v in car_box]
        bw, bh = bx2 - bx1, by2 - by1
        if bx1 + 0.1 * bw <= x <= bx2 - 0.1 * bw and by1 <= y <= by2 + 0.1 * bh:
            return False  # on this car: it is this car, back at its usual spot
        if fr.raw_text not in st.parked_logged:
            st.parked_logged.add(fr.raw_text)
            log.info("%s [%s] %s is a parked car's plate (same spot as before), "
                     "not this car's: skipped", st.camera, st.event_id, fr.raw_text)
        return True

    def _analyse_vehicle(self, st: EventState, car: np.ndarray) -> None:
        st.body_type, st.body_confidence, st.appearance = self.vehicle_model.analyse(car)
        log.debug("event %s body=%s (%.2f), vehicle model %.0f ms", st.event_id,
                  st.body_type, st.body_confidence, self.vehicle_model.ms)
        if st.read_id is not None:  # already saved: add what the model saw
            self.storage.update_read(st.read_id, body_type=st.body_type,
                                     appearance=to_blob(st.appearance))
        if self.notifier is not None and st.body_type:
            self.notifier.update(st.event_id, body_type=st.body_type)

    def busy(self) -> bool:
        """A car is being read now: background jobs wait so it gets the CPU."""
        return bool(self.events)

    def end_event(self, event_id: str, ended: float | None = None, swept: bool = False) -> None:
        """The car left (Frigate ended the event at ``ended``), or the event went quiet
        (``swept``: a parked car may still be there, so no departure time is set)."""
        with self._lock:
            st = self.events.pop(event_id, None)
        if st is None:
            if ended:  # Frigate's end after the event was swept: the car has left now
                self.storage.set_departed(event_id, float(ended))
            return
        if st.voter.result() is None:
            log.info("%s [%s] ended: no plate found in %d frame(s)%s", st.camera, event_id,
                     st.frames_analysed, "" if st.frames_analysed else
                     " (no frames analysed: check that Frigate is reachable)")
            if self.notifier is not None and self.notifier.enabled:
                self.notifier.note("", st.camera, "skipped", "a car was seen but no plate was read")
            return
        self._maybe_publish(st, final=True)
        if st.read_id is not None and not swept:
            self.storage.set_departed(event_id, float(ended or time.time()))

    def sweep(self, max_age: float = 180.0) -> None:
        """Finalise events Frigate never ended (restarts, dropped messages)."""
        now = time.time()
        with self._lock:
            stale = [e for e, st in self.events.items() if now - st.last_update > max_age]
        for event_id in stale:
            self.end_event(event_id, swept=True)

    def unsure_due(self, after: float, now: float | None = None) -> list[str]:
        """Events with a read that is still not confident ``after`` seconds after the car
        was seen: a parked car never ends its event, so don't wait for the end."""
        if after <= 0:
            return []
        now = time.time() if now is None else now
        with self._lock:
            events = list(self.events.values())
        return [st.event_id for st in events
                if st.published_key is None and not st.unsure_sent
                and now - st.started >= after and st.voter.result() is not None]

    def notify_unsure(self, event_id: str) -> None:
        """Send the best read so far as an unsure read (stored for review too). The
        event stays open: a later frame can still publish the plate when it's sure."""
        st = self.events.get(event_id)
        if st is None or st.published_key is not None or st.unsure_sent:
            return
        st.unsure_sent = True
        self._maybe_publish(st, final=True, learn=False)

    # ============================================================ deciding
    def resolve(self, vote: Vote, features: list[float] | None = None,
                frames: list[FrameRead] | None = None, appearance: np.ndarray | None = None) -> dict:
        plate = vote.plate
        known = vote.match.known if vote.match else None
        emirate, emirate_conf, emirate_src = plate.emirate, 1.0, "learned"
        if known is not None and known.plate.emirate != UNKNOWN:
            emirate, emirate_conf, emirate_src = known.plate.emirate, 1.0, "known-plate"
        elif emirate == UNKNOWN:
            hints = emirates_for_code(plate.code)
            features = features or vote.best_frame.features
            emirate, emirate_conf = self.classifier.predict(
                features, hints, (self.s.default_emirate or UNKNOWN))
            emirate_src = "visual+format" if self.classifier.visual_probs(features) else "format"
            # Built-in design knowledge: only Ajman and Abu Dhabi plates have red
            # on them (Ajman a red word, Abu Dhabi a red logo). Red on the plate
            # beats the default emirate and any learned guess of a plain emirate.
            used = frames or [vote.best_frame]
            red_em = red_mark_emirate([fr.red_mark for fr in used], hints or set(EMIRATES),
                                      [fr.red_shape for fr in used])
            if red_em:
                agrees = emirate == red_em
                emirate, emirate_src = red_em, "plate-design"
                emirate_conf = max(0.75, emirate_conf) if agrees else 0.75
            elif emirate not in RED_MARK_EMIRATES and red_mark_emirate(
                    [fr.red_mark for fr in used], RED_MARK_EMIRATES & {"AJM"}):
                # Red on the plate but Ajman/Abu Dhabi can't be told apart: it is
                # certainly not a plain emirate (Dubai...), so don't guess one.
                emirate, emirate_conf, emirate_src = UNKNOWN, 0.0, "plate-design"
            # A custom UAE OCR model predicts the emirate directly: average its
            # votes over the frames and use it when it beats the visual kNN.
            model_votes: dict[str, float] = {}
            for fr in frames or [vote.best_frame]:
                if fr.region in hints or (fr.region and not hints):
                    model_votes[fr.region] = model_votes.get(fr.region, 0.0) + fr.region_confidence
            if model_votes:
                n = max(1, sum(1 for fr in (frames or [vote.best_frame]) if fr.region))
                best = max(model_votes, key=model_votes.get)
                conf = model_votes[best] / n
                if conf >= 0.6 and conf > emirate_conf:
                    emirate, emirate_conf, emirate_src = best, conf, "ocr-model"
        plate = plate.with_emirate(emirate)
        # SECURITY: `known` (what gate automations use) must not be granted on a
        # fuzzy match, or a plate one similar-looking character away from yours
        # (A 12346 vs A 12345) would open the gate. Trust requires one frame that
        # read the plate exactly, a misread you confirmed before (alias), or the
        # exact number with the code simply not read (common on Dubai plates).
        trusted = False
        via = vote.match.via if vote.match else None
        # A valid guest pass for this plate: looked up by the plate itself, not by the kind
        # of entry the read matched (a plate you corrected is also a "learned" entry).
        guest = None
        if known is not None and known.source not in TRUSTED_SOURCES:
            guest = self.guests.pass_for(known.plate.with_emirate(plate.emirate)
                                         if known.plate.emirate == UNKNOWN else known.plate)
        if known is not None and (known.source in TRUSTED_SOURCES or guest is not None):
            for fr in frames or [vote.best_frame]:
                m = fr.match
                if m is None or m.known.plate.key != known.plate.key:
                    continue
                if m.via in ("exact", "alias"):
                    trusted, via = True, m.via
                    break
                if normalize(fr.raw_text) == known.plate.number and \
                        not self.knowledge.number_is_ambiguous(fr.raw_text):
                    trusted, via = True, "number"  # exact number, code not read
        # SECURITY: your plate read off the car Frigate is following (e.g. your car parked
        # beside the one arriving) is not that car: no gate, no "arrived" for your car.
        doubt = None
        if trusted:
            support = [fr for fr in frames or [vote.best_frame]
                       if fr.match and fr.match.known.plate.key == known.plate.key]
            if support and all(fr.on_car is False for fr in support):
                trusted, doubt = False, "off-car"
            # SECURITY: a trained model can answer one of your plates for a picture without
            # a readable plate (it learned your cars best): the built-in model must agree.
            elif any(fr.confirmed is False for fr in support) and not any(
                    fr.confirmed or fr.source == "frigate" for fr in support):
                trusted, doubt = False, "unconfirmed"
        # Code not read and several registered plates have this number: say so
        # instead of guessing (never trusted).
        possible = []
        if known is None and not plate.code:
            possible = self.knowledge.plates_with_number(plate.number)
            possible = possible if len(possible) > 1 else []
            # Your cars that share this number can be told apart by their look.
            pick, _ = self.gallery.pick([kp.plate.key for kp in possible], appearance)
            if pick:
                known = next(kp for kp in possible if kp.plate.key == pick)
                plate, possible, via = known.plate, [], "appearance"
                if known.plate.emirate == UNKNOWN:
                    plate = known.plate.with_emirate(emirate)
                # Same proof as a "number" match (exact number, code not read), plus the
                # car looking like this one and clearly not like your other car.
                trusted = known.source in TRUSTED_SOURCES and any(
                    normalize(fr.raw_text) == known.plate.number for fr in frames or [vote.best_frame])
                emirate_conf, emirate_src = 1.0, "known-plate"
        looks_like, looks_score = None, 0.0
        if appearance is not None:
            mine = [k for k, kp in self.knowledge.known.items()
                    if kp.source in TRUSTED_SOURCES and self.gallery.samples(k)]
            key, looks_score = self.gallery.looks_like(mine, appearance)
            if key:
                kp = self.knowledge.known[key]
                looks_like = kp.name or kp.plate.display
        return {
            **plate.to_dict(),
            "possible": [{"plate": kp.plate.display, "name": kp.name} for kp in possible],
            "confidence": round(vote.score, 3),
            "emirate_confidence": round(emirate_conf, 3),
            "emirate_source": emirate_src,
            "frames": vote.frames,
            "raw": vote.best_frame.raw_text,
            "ocr_source": vote.best_frame.source,
            "match": via,
            "match_distance": round(vote.match.distance, 2) if vote.match else None,
            "known": trusted,
            "doubt": doubt,
            # A guest pass made this plate trusted for now (gate, name): until when.
            "guest": bool(trusted and guest is not None),
            "guest_until": guest["until"] if trusted and guest is not None else None,
            # Which of your plates it is (the read may lack the code): for gates.
            "known_key": known.plate.key if trusted and known is not None else None,
            "seen_before": known is not None or bool(possible),
            # Information only, never used for `known`: which of your cars this looks like.
            "looks_like": looks_like,
            "looks_like_score": looks_score,
            # Show the code with each name ("My car (A) or Car 2 (B)") so a mix-up in
            # the registered names is visible.
            "name": (guest["name"] or known.name) if trusted and guest is not None
                    else known.name if known else " or ".join(
                f"{kp.name} ({kp.plate.code})" if kp.name else kp.plate.display
                for kp in sorted(possible, key=lambda k: k.plate.code)),
        }

    def _best_crop_frame(self, st: EventState, vote: Vote) -> FrameRead:
        if vote.best_frame.crop_jpeg:
            return vote.best_frame
        same = [f for f in st.voter.frames if f.crop_jpeg and (
            (f.match and f.match.known.plate.compact == vote.plate.compact)
            or any(c.plate.compact == vote.plate.compact for c in f.candidates[:1]))]
        return same[0] if same else vote.best_frame

    def _plate_details(self, result: dict) -> dict:
        """Model, colour and notes you entered for this plate (registered plates only)."""
        d = self.storage.known_details(result["key"])
        out = {"make_model": d.get("make_model") or "", "plate_colour": d.get("colour") or "",
               "notes": d.get("notes") or ""}
        if d.get("body_type"):  # the body type you set wins over the detected one
            out["body_type"] = d["body_type"]
        return out

    def _clear(self, st: EventState, vote: Vote) -> bool:
        """The plate was read clearly at least once this visit (the OCR at least
        ``clear_read_confidence`` sure). A far, blurry read is not decided on while the car
        is still coming; the voting and the matching to your plates do the rest."""
        need = float(self.s.raw.get("clear_read_confidence", 0.7) or 0)
        if need <= 0:
            return True
        clear = any(fr.ocr_confidence >= need for fr in st.voter.frames or [vote.best_frame])
        if not clear and not st.waited_for_clear:
            st.waited_for_clear = True
            log.info("%s [%s] %s read but not clearly (%.0f%%): waiting for a clearer picture",
                     st.camera, st.event_id, vote.plate.display, 100 * vote.best_frame.ocr_confidence)
        return clear

    def _visits(self, result: dict, now: float) -> dict:
        """Earlier visits of this plate: for "first time seen" automations. When the read
        could be one of several of your cars, count their visits: it is not a new car."""
        plates = [Plate(result["code"], result["number"], result["emirate"])]
        if result.get("possible"):
            plates = [kp.plate for kp in self.knowledge.plates_with_number(result["number"])] or plates
        visits, last = 0, None
        for plate in plates:
            v = self.storage.visits(plate, before=now)
            visits += v["visits"]
            if v["last"] and (last is None or v["last"] > last):
                last = v["last"]
        return {"arrived": now, "visits_before": visits, "last_visit": last,
                "first_visit": visits == 0 and not result.get("possible")}

    def _maybe_publish(self, st: EventState, final: bool, learn: bool = True) -> None:
        self.guests.sync()
        vote = st.voter.result()
        if vote is None:
            return
        crop_frame = self._best_crop_frame(st, vote)
        result = self.resolve(vote, crop_frame.features, st.voter.frames, st.appearance)
        confident = vote.score >= float(self.s.min_confidence) or vote.match is not None
        if result.get("doubt"):
            # Your plate, but not on this car or not confirmed: kept for review as an
            # unsure read, never announced as your car. The match ("off-car" or
            # "unconfirmed", not "exact") keeps anything from being learned from it.
            confident = False
            result.update(name="", known_key=None, match=result["doubt"])
            if not st.off_car_logged:
                st.off_car_logged = True
                why = ("not on the car Frigate is following (a parked car's plate?)"
                       if result["doubt"] == "off-car" else
                       "the built-in model doesn't read it in the same picture")
                log.info("%s [%s] %s was read, but %s: not treated as your car, no gate",
                         st.camera, st.event_id, vote.plate.display, why)
        # Early publish keeps gate automations fast: a known plate on the first
        # frame (also one of your cars told apart by its look), or three frames that agree.
        ready = final or vote.match is not None or vote.frames >= 3 or (
            result["known"] and result["match"] == "appearance")
        if not ready:
            return
        if not final and not confident:
            return
        if not final and not self._clear(st, vote):
            return  # far or blurry: keep reading while the car comes closer
        if st.published_key == result["key"] and not final:
            return
        fields = dict(
            camera=st.camera, event_id=st.event_id, raw_text=result["raw"],
            ocr_confidence=vote.best_frame.ocr_confidence, emirate=result["emirate"],
            code=result["code"], number=result["number"], confidence=result["confidence"],
            frames=len(st.voter.frames), match_via=result["match"], known_name=result["name"],
            vehicle_colour=st.vehicle_colour, body_type=st.body_type,
            looks_like=result["looks_like"], looks_score=result["looks_like_score"] or None,
        )
        if st.read_id is None:
            st.read_id = self.storage.insert_read(
                ts=st.started, features=crop_frame.features, crop_jpeg=crop_frame.crop_jpeg,
                vehicle_jpeg=st.vehicle_jpeg, appearance=to_blob(st.appearance), **fields)
        else:
            if crop_frame.crop_jpeg:  # keep the stored crop in step with the winning read
                self.storage.crop_path(st.read_id, "plate").write_bytes(crop_frame.crop_jpeg)
                if crop_frame.features:
                    fields.update(features=json.dumps(crop_frame.features),
                                  feature_version=FEATURE_VERSION)
                fields["has_crop"] = 1
            self.storage.update_read(st.read_id, **fields)
        result.update(read_id=st.read_id, camera=st.camera, event_id=st.event_id,
                      label=st.label, timestamp=st.started, final=final,
                      vehicle_colour=st.vehicle_colour, body_type=st.body_type,
                      **self._visits(result, st.started))
        result.update(self._plate_details(result))
        learn = final and learn
        if learn and self.s.auto_learn and vote.match and vote.match.via in ("exact", "alias") \
                and result["emirate"] != UNKNOWN and crop_frame.features:
            self.classifier.add(crop_frame.features, result["emirate"])  # self-training
        if learn and self.s.auto_learn and result["known"] and result["match"] in ("exact", "alias"):
            self.gallery.add(result["key"], st.appearance)  # your car's look, learned
        should_publish = confident and (
            result["known"] or result["seen_before"] or self.s.publish_unknown_plates)
        if should_publish and st.published_key != result["key"]:
            result["revised"] = st.published_key is not None
            st.published_key = result["key"]
            log.info("%s [%s] %s conf=%.2f frames=%d match=%s, %.1f s after the car was seen%s",
                     st.camera, st.event_id, result["display"], result["confidence"],
                     result["frames"], result["match"], time.time() - st.started,
                     " (revised)" if result["revised"] else "")
            for pub in self.publishers:
                try:
                    # No plate crop (e.g. only Frigate's LPR text was read): show the car.
                    pub(result, crop_frame.crop_jpeg or st.vehicle_jpeg)
                except Exception:  # noqa: BLE001
                    log.exception("publisher failed")
        elif final and not confident and not (st.unsure_sent and learn):
            log.info("%s [%s] low-confidence read %s (%.2f) kept for review", st.camera,
                     st.event_id, result["display"], result["confidence"])
        if final and st.published_key is None and self.notifier is not None \
                and self.notifier.enabled:
            # Not published (an unsure read, or an unknown plate with publish_unknown_plates
            # off), but a car did arrive: still tell the notifier, marked when unsure.
            self.notifier(dict(result, unsure=not confident), crop_frame.crop_jpeg or st.vehicle_jpeg)

    # ============================================================= learning
    def _learn_text(self, raw: str, plate: Plate) -> None:
        text = normalize(raw)
        if not text:
            return
        if self.knowledge.is_other_known(text, plate):
            # The OCR read another car you know (one parked in the picture, say):
            # remembering "A 12345 means this car" would turn that car into this one.
            log.info("Not learned as a misread of %s: %s is another car you know, "
                     "probably in the picture too", plate.display, text)
            return
        pairs = align(text, plate.compact)
        if sum(a != b for a, b in pairs) <= MAX_LEARNED_EDITS:
            # Only misreads a camera really makes: a fix that changes most of the plate
            # is another car's plate, not a lesson in which characters look alike.
            for a, b in pairs:
                self.knowledge.confusion.add(a, b)
                self.storage.add_confusion(a, b)
        self.knowledge.add_alias(raw, plate)
        self.storage.save_alias(text, plate)

    def _learn_read(self, read: dict, plate: Plate, status: str, remember: bool, name: str) -> dict:
        self._learn_text(read.get("raw_text") or "", plate)
        if read.get("features") and plate.emirate != UNKNOWN:
            self.classifier.add(json.loads(read["features"]), plate.emirate)
        self.storage.update_read(read["id"], status=status, emirate=plate.emirate,
                                 code=plate.code, number=plate.number)
        self.gallery.add(plate.key, from_blob(read.get("appearance")))
        # Every verified plate becomes a spelling reference ("seen before");
        # it is only *trusted* (known=true) if you register it explicitly.
        source = "user" if remember else "learned"
        existing = self.knowledge.known.get(plate.key)
        if existing and existing.source in TRUSTED_SOURCES:
            source = existing.source
        kp = KnownPlate(plate, name or (existing.name if existing else ""), source)
        if existing is not None and existing.source == "guest":
            # Plate of a valid guest pass: stays a guest until the pass ends, then is
            # this learned plate (with its name).
            self.guests.restore_as(kp)
        else:
            self.knowledge.add_known(kp)
        self.storage.save_known(kp)
        if name:
            self.storage.update_read(read["id"], known_name=name)
        return self.storage.get_read(read["id"])

    def confirm(self, read_id: int, remember: bool = False, name: str = "") -> dict | None:
        read = self.storage.get_read(read_id)
        if not read:
            return None
        plate = Plate(read["code"] or "", read["number"] or "", read["emirate"] or UNKNOWN)
        return self._learn_read(read, plate, "confirmed", remember, name)

    def correct(self, read_id: int, plate: Plate, remember: bool = False, name: str = "") -> dict | None:
        read = self.storage.get_read(read_id)
        if not read:
            return None
        same = (read["code"], read["number"], read["emirate"]) == (plate.code, plate.number, plate.emirate)
        return self._learn_read(read, plate, "confirmed" if same else "corrected", remember, name)

    def delete_read(self, read_id: int) -> bool:
        """Remove a read and its pictures. What was already learned from it stays."""
        return self.storage.delete_read(read_id)

    def reject(self, read_id: int) -> None:
        self.storage.update_read(read_id, status="rejected")

    def register_plate(self, plate: Plate, name: str) -> None:
        kp = KnownPlate(plate, name, "user")
        self.knowledge.add_known(kp)
        self.storage.save_known(kp)

    def rename_plate(self, key: str, name: str) -> bool:
        """Change a plate's name without changing whether it is trusted."""
        kp = self.knowledge.known.get(key)
        if kp is None:
            return False
        # A renamed option plate becomes a UI plate, so the options don't undo the rename.
        source = "user" if kp.source in TRUSTED_SOURCES else kp.source
        self.knowledge.add_known(KnownPlate(kp.plate, name, source))
        self.storage.rename_known(key, name, source)
        return True

    def unregister_plate(self, key: str) -> None:
        self.knowledge.remove_known(key)
        self.storage.delete_known(key)

    def describe_car(self, img: np.ndarray) -> dict:
        """What the add-on sees in a car picture (Test image tab): colour, body type,
        and which of your cars it looks like, with that car's make and model."""
        out: dict = {"vehicle_colour": vehicle_colour(img), "vehicle_model": self.vehicle_model is not None,
                     "body_type": None, "body_confidence": 0.0, "looks_like": None, "similar": [],
                     "appearance": None}
        if self.vehicle_model is None:
            return out
        body, conf, f = self.vehicle_model.analyse(img)
        out.update(body_type=body, body_confidence=conf, appearance=f)
        mine = {k: kp for k, kp in self.knowledge.known.items() if kp.source in TRUSTED_SOURCES}

        def car(key: str, score: float) -> dict:
            kp, d = mine[key], self.storage.known_details(key)
            return {"key": key, "name": kp.name, "emirate": kp.plate.emirate, "code": kp.plate.code,
                    "number": kp.plate.number, "score": round(score, 3), "samples": self.gallery.samples(key),
                    "make_model": d.get("make_model") or "", "colour": d.get("colour") or "",
                    "body_type": d.get("body_type") or ""}
        scored = [(k, s) for k in mine if (s := self.gallery.similarity(k, f)) is not None]
        out["similar"] = [car(k, s) for k, s in sorted(scored, key=lambda kv: kv[1], reverse=True)[:5]]
        key, score = self.gallery.looks_like(list(mine), f)
        if key:
            out["looks_like"] = car(key, score)
        return out

    def backfill_appearance(self, limit: int = 2000, pause: float = 0.02) -> int:
        """Body type and look of reads saved before 0.4.0, from their car pictures, so
        your cars are recognised by their look straight away. Returns the number of
        your cars' pictures learned. Runs slowly on purpose (``pause`` between reads)."""
        if self.vehicle_model is None:
            return 0
        learned = 0
        for r in self.storage.reads_without_appearance(limit):
            img = self.storage.vehicle_image(r["id"])
            body, _, f = self.vehicle_model.analyse(img) if img is not None else (None, 0.0, None)
            # '' / empty: measured, nothing usable, so it isn't tried again.
            self.storage.update_read(r["id"], body_type=body or "",
                                     appearance=to_blob(f) if f is not None else b"")
            verified = r["status"] in ("confirmed", "corrected") or (
                r["status"] == "auto" and r["match_via"] in ("exact", "alias"))
            if f is not None and verified:
                self.gallery.add(Plate(r["code"] or "", r["number"] or "", r["emirate"] or UNKNOWN).key, f)
                learned += 1
            if pause:
                time.sleep(pause)
            while self.busy():  # a car is in view: it comes first
                time.sleep(1)
        return learned

    def learning_summary(self) -> dict:
        known = list(self.knowledge.known.values())
        return {
            "trusted_plates": sum(1 for k in known if k.source in TRUSTED_SOURCES),
            "learned_plates": sum(1 for k in known if k.source == "learned"),
            "aliases": len(self.knowledge.aliases),
            "top_confusions": self.knowledge.confusion.top_confusions(),
            "emirate_samples": self.classifier.counts(),
            "emirates": EMIRATES,
            "ocr_model": getattr(self.recognizer, "model_name", None),
            "inference_device": getattr(self.recognizer, "device", None),
            "vehicle_model": self.vehicle_model is not None,
            "vehicle_model_ms": round(self.vehicle_model.ms, 1) if self.vehicle_model else None,
            "cars_learned": sum(1 for k in self.knowledge.known if self.gallery.samples(k) >= 2),
            # Your cars and how many pictures of each the appearance model has learned.
            "cars_by_look": sorted(
                ({"key": k, "name": kp.name, "emirate": kp.plate.emirate, "code": kp.plate.code,
                  "number": kp.plate.number, "samples": self.gallery.samples(k)}
                 for k, kp in self.knowledge.known.items() if kp.source in TRUSTED_SOURCES),
                key=lambda c: (-c["samples"], c["name"] or c["key"])),
            **self.storage.stats(),
        }
