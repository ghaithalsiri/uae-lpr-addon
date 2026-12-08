"""UAE licence plate grammar.

A UAE plate is made of three parts:

* the emirate (Dubai, Abu Dhabi, Sharjah, ...), printed as text/logo on the plate;
* a *category code*: one or two Latin letters (Dubai, Ajman, RAK, UAQ, Fujairah)
  or a number (Abu Dhabi 1-50, Sharjah 1-4);
* the plate number: 1 to 5 digits, never starting with 0.

Generic OCR models read only the Latin characters, so this module turns a raw
OCR string such as ``"A12345"``, ``"8I2345"`` or ``"1412345"`` into ranked,
UAE-valid candidates with a hint of which emirates they could belong to.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

EMIRATES: dict[str, str] = {
    "DXB": "Dubai",
    "AUH": "Abu Dhabi",
    "SHJ": "Sharjah",
    "AJM": "Ajman",
    "UAQ": "Umm Al Quwain",
    "RAK": "Ras Al Khaimah",
    "FUJ": "Fujairah",
}
UNKNOWN = "UNK"

# Which category codes each emirate issues. These are deliberately permissive:
# they are used as a soft prior, never as a hard filter, and anything the user
# confirms in the review UI is accepted whatever its shape.
LETTER_CODE_EMIRATES = {
    1: {"DXB", "AJM", "UAQ", "RAK", "FUJ"},  # single letter
    2: {"DXB"},  # Dubai issues two-letter codes (AA, BB, ...)
}
NUMERIC_CODE_RANGES = {
    "AUH": range(1, 51),
    "SHJ": range(1, 5),
}

# Characters generic OCR models commonly confuse. Used when a character sits in
# a slot that must be a digit (or a letter) according to the plate grammar.
LETTER_TO_DIGIT = {
    "O": "0", "D": "0", "Q": "0", "U": "0",
    "I": "1", "L": "1", "J": "1", "T": "7",
    "Z": "2", "S": "5", "B": "8", "G": "6", "A": "4", "E": "8",
}
DIGIT_TO_LETTER = {
    "0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "7": "T", "8": "B",
}
# Visually similar pairs (both directions) - cheaper substitutions in matching.
SIMILAR_PAIRS = {
    frozenset(p)
    for p in [
        ("0", "O"), ("0", "D"), ("0", "Q"), ("O", "D"), ("O", "Q"), ("1", "I"),
        ("1", "L"), ("1", "7"), ("2", "Z"), ("5", "S"), ("8", "B"), ("6", "G"),
        ("3", "8"), ("5", "6"), ("6", "8"), ("4", "A"), ("M", "N"), ("V", "Y"),
        ("U", "V"), ("C", "G"), ("E", "F"), ("P", "R"), ("K", "X"), ("H", "M"),
    ]
}

_ALNUM = re.compile(r"[^A-Z0-9]")


def normalize(text: str) -> str:
    """Uppercase and keep only A-Z/0-9."""
    return _ALNUM.sub("", (text or "").upper())


@dataclass(frozen=True)
class Plate:
    """A structured UAE plate. ``emirate`` may be UNKNOWN."""

    code: str
    number: str
    emirate: str = UNKNOWN

    @property
    def compact(self) -> str:
        """Code + number, no emirate: the part the OCR can actually see."""
        return f"{self.code}{self.number}"

    @property
    def key(self) -> str:
        """Canonical identity, e.g. ``DXB A 12345``."""
        return f"{self.emirate} {self.code} {self.number}".replace("  ", " ").strip()

    @property
    def display(self) -> str:
        name = EMIRATES.get(self.emirate, "")
        parts = [p for p in (name, self.code, self.number) if p]
        return " ".join(parts)

    def with_emirate(self, emirate: str) -> "Plate":
        return Plate(self.code, self.number, emirate)

    def to_dict(self) -> dict:
        return {
            "emirate": self.emirate,
            "emirate_name": EMIRATES.get(self.emirate, "Unknown"),
            "code": self.code,
            "number": self.number,
            "plate": f"{self.code} {self.number}".strip(),
            "key": self.key,
            "display": self.display,
        }


@dataclass
class Candidate:
    plate: Plate
    score: float  # 0..1, grammar-adjusted
    emirate_hints: set[str] = field(default_factory=set)
    substitutions: int = 0
    reason: str = ""


def emirates_for_code(code: str) -> set[str]:
    """Emirates that could issue this category code."""
    if not code:
        return set(EMIRATES)  # very old plates had no code
    if code.isalpha():
        return set(LETTER_CODE_EMIRATES.get(len(code), set()))
    if code.isdigit():
        value = int(code)
        return {em for em, rng in NUMERIC_CODE_RANGES.items() if value in rng}
    return set()


def is_valid_number(number: str) -> bool:
    return number.isdigit() and 1 <= len(number) <= 5 and not number.startswith("0")


def parse_key(text: str) -> Plate | None:
    """Parse a user-typed plate such as ``"DXB A 12345"``, ``"Dubai A12345"``,
    ``"AUH 14 1234"`` or ``"A 12345"`` (unknown emirate)."""
    raw = (text or "").upper().strip()
    emirate = UNKNOWN
    for code, name in EMIRATES.items():
        for token in (name.upper(), code):
            if raw.startswith(token + " ") or raw.startswith(token + "-"):
                emirate = code
                raw = raw[len(token):]
                break
        if emirate != UNKNOWN:
            break
    tokens = [t for t in re.split(r"[\s\-_/]+", raw) if t]
    if len(tokens) >= 2 and tokens[-1].isdigit():
        code, number = "".join(tokens[:-1]), tokens[-1]
        code = normalize(code)
        if is_valid_number(number) and (code.isalpha() or code.isdigit()):
            return Plate(code, number, emirate)
    compact = normalize(raw)
    m = re.fullmatch(r"([A-Z]{1,2})(\d{1,5})", compact)
    if m:
        return Plate(m.group(1), m.group(2), emirate)
    if compact.isdigit() and 1 <= len(compact) <= 5:
        return Plate("", compact, emirate)
    return None


# Near-identical glyph pairs cost less than looser lookalikes when coerced.
STRONG_PAIRS = {frozenset(p) for p in [("O", "0"), ("D", "0"), ("Q", "0"), ("I", "1"),
                                       ("S", "5"), ("B", "8"), ("Z", "2")]}
STRONG_PENALTY = 0.8
WEAK_PENALTY = 0.6
# Prior on plate-number length: 4-5 digit numbers are by far the most common.
NUMBER_LENGTH_PRIOR = {5: 1.0, 4: 0.97, 3: 0.9, 2: 0.85, 1: 0.8}


def _coerce(s: str, want_digit: bool) -> tuple[str, float] | None:
    """Force every char to a digit (or a letter). Returns (text, penalty)."""
    table = LETTER_TO_DIGIT if want_digit else DIGIT_TO_LETTER
    out, factor = [], 1.0
    for ch in s:
        if ch.isdigit() == want_digit:
            out.append(ch)
        elif ch in table:
            out.append(table[ch])
            factor *= STRONG_PENALTY if frozenset((ch, table[ch])) in STRONG_PAIRS else WEAK_PENALTY
        else:
            return None
    return "".join(out), factor


def _letters_to_digits(s: str) -> tuple[str, float] | None:
    return _coerce(s, want_digit=True)


def _digits_to_letters(s: str) -> tuple[str, float] | None:
    return _coerce(s, want_digit=False)


def parse_ocr(raw_text: str, confidence: float = 1.0) -> list[Candidate]:
    """Turn a raw OCR string into ranked UAE plate candidates.

    Returns an empty list if nothing plausible can be made of it.
    """
    s = normalize(raw_text)
    if not s or len(s) > 8:
        return []
    digits_only = s.isdigit()
    found: dict[str, Candidate] = {}

    def add(code: str, number: str, penalty: float, prior: float, reason: str) -> None:
        if not is_valid_number(number):
            return
        hints = emirates_for_code(code)
        if code and not hints:
            return
        if len(code) == 2:
            prior *= 0.9  # two-letter codes exist (Dubai) but are less common
        score = min(1.0, confidence * prior * penalty * NUMBER_LENGTH_PRIOR[len(number)])
        plate = Plate(code, number)
        subs = sum(1 for a, b in zip(s, code + number) if a != b)
        cur = found.get(plate.compact)
        if cur is None or cur.score < score:
            found[plate.compact] = Candidate(plate, score, hints, subs, reason)

    # Try every split of the string into (code, number) and (number, code),
    # coercing each side to the character class the grammar demands.
    for split in range(0, min(3, len(s)) + 1):
        head, tail = s[:split], s[split:]
        if not tail:
            continue
        # Letter code first (Dubai "A 12345", two-row plates read top line first).
        if head:
            lt = _digits_to_letters(head)
            dg = _letters_to_digits(tail)
            if lt and dg:
                add(lt[0], dg[0], lt[1] * dg[1], 1.0, "letter-code")
            # Numeric code first (Abu Dhabi "14 12345", Sharjah "3 1234").
            hc = _letters_to_digits(head)
            if hc and dg and hc[0].isdigit() and not hc[0].startswith("0"):
                # A pure-digit read of 5 or fewer characters is almost always
                # the number alone with the code missed (generic models skip
                # Dubai's code under the logo and Abu Dhabi's red box), so do
                # not carve a code out of it. 6-7 digits must contain a code.
                prior = 0.5 if (digits_only and len(s) <= 5) else 0.9
                add(hc[0], dg[0], hc[1] * dg[1], prior, "numeric-code")
        else:
            dg = _letters_to_digits(tail)
            if dg:
                add("", dg[0], dg[1], 0.95 if digits_only else 0.45, "no-code")
    # The recogniser marks a code it recovered separately as "CODE NUMBER". It
    # saw where the code ends, so this split beats reading it all as one number.
    m = re.fullmatch(r"\s*([A-Z]{1,2}|[1-9]\d?)\s+(\d{1,5})\s*", (raw_text or "").upper())
    if m:
        add(m.group(1), m.group(2), 1.0, 1.15 / NUMBER_LENGTH_PRIOR[len(m.group(2))], "recovered-code")
    # Number first, letter code last (some two-row plates are read bottom-up).
    m = re.fullmatch(r"(\d{1,5})([A-Z]{1,2})", s)
    if m:
        add(m.group(2), m.group(1), 1.0, 0.7, "reversed")

    return sorted(found.values(), key=lambda c: c.score, reverse=True)
