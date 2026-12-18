"""Everything that makes the recogniser get better with use.

1. **Alias memory** - "the OCR said ``8I2345`` and the truth was ``DXB B 12345``".
   Exact repeats of a corrected misread are fixed instantly.
2. **Confusion model** - every correction is aligned character-by-character and
   the substitutions are counted (e.g. the camera keeps reading ``B`` as ``8``).
   Learned confusions make those substitutions cheap when matching.
3. **Known-plate matching** - a weighted edit distance (using the confusion
   model) snaps noisy reads onto plates you have registered or confirmed.
4. **Multi-frame voting** - a car produces several frames per Frigate event;
   candidates are accumulated and the strongest one wins.

The emirate classifier (visual learning) lives in ``emirate.py``.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from dataclasses import dataclass, field

from .uae_plates import SIMILAR_PAIRS, UNKNOWN, Candidate, Plate, normalize


# ---------------------------------------------------------------- alignment
def align(src: str, dst: str) -> list[tuple[str, str]]:
    """Levenshtein alignment. Returns (src_char, dst_char) pairs; '' = gap."""
    n, m = len(src), len(dst)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if src[i - 1] == dst[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
    pairs: list[tuple[str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (src[i - 1] != dst[j - 1]):
            pairs.append((src[i - 1], dst[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            pairs.append((src[i - 1], ""))
            i -= 1
        else:
            pairs.append(("", dst[j - 1]))
            j -= 1
    return pairs[::-1]


# ---------------------------------------------------------- confusion model
class ConfusionModel:
    """Learned P(true char | OCR char), used to price substitutions."""

    def __init__(self) -> None:
        self.counts: dict[tuple[str, str], int] = defaultdict(int)
        self.totals: dict[str, int] = defaultdict(int)
        self._lock = threading.Lock()

    def add(self, ocr_char: str, true_char: str, n: int = 1) -> None:
        with self._lock:
            self.counts[(ocr_char, true_char)] += n
            self.totals[ocr_char] += n

    def learn(self, ocr_text: str, true_text: str) -> list[tuple[str, str]]:
        """Record a correction. Returns the (ocr, true) pairs learned."""
        learned = []
        for a, b in align(normalize(ocr_text), normalize(true_text)):
            self.add(a, b)
            if a != b:
                learned.append((a, b))
        return learned

    def sub_cost(self, a: str, b: str) -> float:
        if a == b:
            return 0.0
        base = 0.5 if frozenset((a, b)) in SIMILAR_PAIRS else 1.0
        total = self.totals.get(a, 0)
        if total:
            # Laplace-smoothed probability the OCR's `a` is really `b`.
            p = self.counts.get((a, b), 0) / (total + 2)
            base = min(base, max(0.1, 1.0 - 2 * p))
        return base

    def indel_cost(self, ch: str, insert: bool) -> float:
        key = ("", ch) if insert else (ch, "")
        total = self.totals.get(key[0], 0)
        if total:
            p = self.counts.get(key, 0) / (total + 2)
            return max(0.3, 1.0 - 2 * p)
        return 1.0

    def distance(self, ocr: str, truth: str) -> float:
        """Weighted edit distance from an OCR string to a candidate truth."""
        n, m = len(ocr), len(truth)
        d = [[0.0] * (m + 1) for _ in range(n + 1)]
        for i in range(1, n + 1):
            d[i][0] = d[i - 1][0] + self.indel_cost(ocr[i - 1], insert=False)
        for j in range(1, m + 1):
            d[0][j] = d[0][j - 1] + self.indel_cost(truth[j - 1], insert=True)
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                d[i][j] = min(
                    d[i - 1][j] + self.indel_cost(ocr[i - 1], insert=False),
                    d[i][j - 1] + self.indel_cost(truth[j - 1], insert=True),
                    d[i - 1][j - 1] + self.sub_cost(ocr[i - 1], truth[j - 1]),
                )
        return d[n][m]

    def top_confusions(self, limit: int = 20) -> list[dict]:
        rows = [
            {"ocr": a or "∅", "truth": b or "∅", "count": c}
            for (a, b), c in self.counts.items()
            if a != b
        ]
        rows.sort(key=lambda r: r["count"], reverse=True)
        return rows[:limit]


# ------------------------------------------------------------ known plates
@dataclass
class KnownPlate:
    plate: Plate
    name: str = ""
    source: str = "config"  # config | user | learned


@dataclass
class Match:
    known: KnownPlate
    distance: float
    via: str  # exact | alias | fuzzy


class Knowledge:
    """In-memory view of everything learned; persisted by ``storage.Storage``."""

    def __init__(self, max_distance: float = 1.0) -> None:
        self.max_distance = max_distance
        self.confusion = ConfusionModel()
        self.aliases: dict[str, Plate] = {}  # normalized OCR text -> truth
        self.known: dict[str, KnownPlate] = {}  # plate.key -> KnownPlate
        self._lock = threading.RLock()

    # ---- learning
    def add_known(self, kp: KnownPlate) -> None:
        with self._lock:
            # Replace an UNKNOWN-emirate entry once the emirate is learned.
            if kp.plate.emirate != UNKNOWN:
                self.known.pop(kp.plate.with_emirate(UNKNOWN).key, None)
            existing = self.known.get(kp.plate.key)
            if existing and existing.name and not kp.name:
                kp.name = existing.name
            self.known[kp.plate.key] = kp

    def remove_known(self, key: str) -> None:
        with self._lock:
            self.known.pop(key, None)

    def add_alias(self, ocr_text: str, truth: Plate) -> None:
        key = normalize(ocr_text)
        if key:
            with self._lock:
                self.aliases[key] = truth

    # ---- inference
    def plates_with_number(self, ocr_text: str) -> list[KnownPlate]:
        """Registered plates whose number is exactly this code-less read."""
        text = normalize(ocr_text)
        if not text.isdigit():
            return []
        with self._lock:
            return [kp for kp in self.known.values() if kp.plate.number == text]

    def number_is_ambiguous(self, ocr_text: str) -> bool:
        """A bare number shared by several registered plates (e.g. A 12345 and B 12345):
        without the code it can't say which one it is."""
        return len(self.plates_with_number(ocr_text)) > 1

    def shares_number(self, plate: Plate) -> bool:
        """Another registered plate has the same number with a different code."""
        with self._lock:
            return sum(1 for kp in self.known.values() if kp.plate.number == plate.number) > 1

    def code_unreadable_for(self, ocr_text: str, plate: Plate) -> bool:
        """The read has no letters, so it can't tell ``plate`` from a registered plate
        with the same number and another letter code (A 12345 vs B 12345)."""
        return not any(c.isalpha() for c in normalize(ocr_text)) and self.shares_number(plate)

    def is_other_known(self, ocr_text: str, plate: Plate) -> bool:
        """The read is exactly the plate of another car you know: it was that car
        (e.g. parked in the picture), not a misread of ``plate``."""
        text = normalize(ocr_text)
        with self._lock:
            return any(kp.plate.compact == text != plate.compact for kp in self.known.values())

    def lookup_alias(self, ocr_text: str) -> Plate | None:
        if self.number_is_ambiguous(ocr_text):
            return None
        alias = self.aliases.get(normalize(ocr_text))
        if alias is not None and self.code_unreadable_for(ocr_text, alias):
            return None  # e.g. a learned "62345 -> B 12345" can't rule out A 12345
        if alias is not None and self.is_other_known(ocr_text, alias):
            return None  # an exact read of a car you know beats a learned misread
        return alias

    def match_known(self, ocr_text: str, emirate: str = UNKNOWN) -> Match | None:
        """Find the registered plate this OCR text most likely is."""
        text = normalize(ocr_text)
        if not text or self.number_is_ambiguous(text):
            return None
        alias = self.lookup_alias(text)
        with self._lock:
            known = list(self.known.values())
        if alias is not None:
            for kp in known:
                if kp.plate.compact == alias.compact and (
                    alias.emirate in (UNKNOWN, kp.plate.emirate)
                ):
                    return Match(kp, 0.0, "alias")
        scored = []
        for kp in known:
            dist = self.confusion.distance(text, kp.plate.compact)
            if (
                emirate != UNKNOWN
                and kp.plate.emirate != UNKNOWN
                and emirate != kp.plate.emirate
            ):
                dist += 0.5
            scored.append((dist, kp))
        if not scored:
            return None
        scored.sort(key=lambda t: t[0])
        best_d, best = scored[0]
        if best_d == 0:
            return Match(best, 0.0, "exact")
        if self.code_unreadable_for(text, best.plate):
            return None  # a near miss without letters can't pick between same-number plates
        # Short plates (e.g. "A 1") are too easy to hit by accident.
        limit = self.max_distance if len(best.plate.compact) >= 4 else self.max_distance / 2
        if best_d > limit:
            return None
        # Ambiguity guard: refuse if a second plate is nearly as close.
        if len(scored) > 1 and scored[1][0] - best_d < 0.5:
            return None
        return Match(best, best_d, "fuzzy")


# ----------------------------------------------------------------- voting
@dataclass
class FrameRead:
    raw_text: str
    ocr_confidence: float
    candidates: list[Candidate]
    source: str = "ocr"  # ocr | frigate
    crop_jpeg: bytes | None = None
    vehicle_jpeg: bytes | None = None
    features: list[float] | None = None
    match: Match | None = None
    region: str | None = None  # emirate predicted by a custom UAE OCR model
    region_confidence: float = 0.0
    red_mark: float | None = None  # share of the plate covered by red (emirate.red_marks)
    red_shape: str | None = None  # "logo" (Abu Dhabi) or "word" (Ajman)
    plate_box: tuple[float, float, float, float] | None = None  # where, in image pixels
    on_car: bool | None = None  # the plate lies on the car Frigate follows (None: unknown)
    ocr_bgr: object = None  # the picture the OCR read (for a second opinion)
    confirmed: bool | None = None  # the built-in model read the same number (None: not asked)


@dataclass
class Vote:
    plate: Plate
    score: float
    frames: int
    best_frame: FrameRead
    match: Match | None = None


@dataclass
class EventVoter:
    """Accumulates per-frame reads of one Frigate tracked object."""

    frames: list[FrameRead] = field(default_factory=list)

    def add(self, frame: FrameRead) -> None:
        self.frames.append(frame)

    def result(self) -> Vote | None:
        tally: dict[str, list] = {}
        for fr in self.frames:
            entries: list[tuple[Plate, float, Match | None]] = []
            if fr.match is not None:
                # A known-plate match outweighs a mere grammar fit.
                bonus = 1.5 if fr.match.via in ("exact", "alias") else 1.2
                entries.append((fr.match.known.plate, fr.ocr_confidence * bonus, fr.match))
            else:
                # Top candidate gets full weight, runners-up a little.
                for rank, cand in enumerate(fr.candidates[:3]):
                    entries.append((cand.plate, cand.score * (1.0 if rank == 0 else 0.3), None))
            for plate, score, match in entries:
                slot = tally.setdefault(plate.compact, [plate, 0.0, 0, fr, score, match])
                slot[1] += score
                slot[2] += 1
                if plate.emirate != UNKNOWN:
                    slot[0] = plate
                if score > slot[4]:
                    slot[3], slot[4] = fr, score
                if match is not None:
                    slot[5] = match
        if not tally:
            return None
        plate, total, count, best_frame, _, match = max(tally.values(), key=lambda s: s[1])
        n = max(1, len(self.frames))
        # Normalised confidence: mean support per frame, capped at 1.
        confidence = min(1.0, total / n)
        return Vote(plate, confidence, count, best_frame, match)
