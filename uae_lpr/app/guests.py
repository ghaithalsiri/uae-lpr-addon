"""Guest passes: a plate that counts as one of your cars for a while.

A guest pass is a plate with a name and a time window (e.g. "today until 23:00"). While the
pass is valid, the plate is trusted like your own cars: it can open the gate (if the pass
says so) and is announced with the guest's name. Before and after, it is an ordinary
plate. Nothing about the plate is changed when the pass ends: it stays "seen before".
"""

from __future__ import annotations

import logging
import threading
import time

from .learning import Knowledge, KnownPlate
from .uae_plates import UNKNOWN, Plate

log = logging.getLogger(__name__)
SOURCE = "guest"


class GuestPasses:
    def __init__(self, storage, knowledge: Knowledge) -> None:
        self.storage = storage
        self.knowledge = knowledge
        self._lock = threading.Lock()
        self._synced = 0.0
        self._in_knowledge: dict[str, KnownPlate] = {}  # key -> what was there before
        self._rows: list[dict] | None = None  # the passes, read again every 10 s or on change
        self._rows_at = 0.0

    # ----------------------------------------------------------- reading
    @staticmethod
    def status(row: dict, now: float | None = None) -> str:
        now = time.time() if now is None else now
        if now < row["start"]:
            return "upcoming"
        return "active" if now <= row["until"] else "expired"

    @staticmethod
    def plate(row: dict) -> Plate:
        return Plate(row["code"] or "", row["number"] or "", row["emirate"] or UNKNOWN)

    def _passes(self) -> list[dict]:
        # Looked up for every frame of a car that matches a plate: don't read the database
        # each time.
        if self._rows is None or time.time() - self._rows_at > 10:
            self._rows, self._rows_at = self.storage.list_guests(), time.time()
        return self._rows

    def _changed(self) -> None:
        self._rows = None

    def list(self, now: float | None = None) -> list[dict]:
        now = time.time() if now is None else now
        out = []
        for r in self._passes():
            p = self.plate(r)
            out.append(dict(r, key=p.key, display=p.display, status=self.status(r, now),
                            opens_gate=bool(r["opens_gate"])))
        return out

    def active(self, now: float | None = None) -> list[dict]:
        return [g for g in self.list(now) if g["status"] == "active"]

    def pass_for(self, plate: Plate, now: float | None = None) -> dict | None:
        """The valid pass for this plate (same code and number; the emirate too when the
        pass names one), else None."""
        for g in self.active(now):
            gp = self.plate(g)
            if gp.code == plate.code and gp.number == plate.number and \
                    gp.emirate in (UNKNOWN, plate.emirate):
                return g
        return None

    def gate_keys(self, now: float | None = None) -> set[str]:
        """Plates of valid passes that open the gate."""
        return {g["key"] for g in self.active(now) if g["opens_gate"]}

    # ----------------------------------------------------------- changing
    @staticmethod
    def _check(start: float, until: float) -> None:
        if until <= start:
            raise ValueError("The pass must end after it starts")
        if until < time.time():
            raise ValueError("This pass would already have ended")

    def _with_emirate(self, plate: Plate) -> Plate:
        """A plate seen before with its emirate (same code and number) is the same car."""
        if plate.emirate == UNKNOWN:
            same = [kp.plate for kp in self.knowledge.known.values() if kp.plate.code == plate.code
                    and kp.plate.number == plate.number and kp.plate.emirate != UNKNOWN]
            if len({p.emirate for p in same}) == 1:
                return same[0]
        return plate

    def add(self, plate: Plate, name: str, start: float, until: float,
            opens_gate: bool = True, notes: str = "") -> dict:
        self._check(start, until)
        plate = self._with_emirate(plate)
        gid = self.storage.add_guest(plate, name.strip(), start, until, opens_gate, notes.strip())
        self._changed()
        log.info("Guest pass added: %s (%s), %s to %s%s", plate.display, name or "no name",
                 time.strftime("%d/%m %H:%M", time.localtime(start)),
                 time.strftime("%d/%m %H:%M", time.localtime(until)),
                 ", opens the gate" if opens_gate else "")
        self.sync(force=True)
        return next(g for g in self.list() if g["id"] == gid)

    def update(self, guest_id: int, plate: Plate, name: str, start: float, until: float,
               opens_gate: bool = True, notes: str = "") -> dict:
        """Change a pass (plate, name, times, gate, notes); an ended pass can be extended."""
        self._check(start, until)
        plate = self._with_emirate(plate)
        if not self.storage.update_guest(guest_id, plate, name.strip(), start, until,
                                         opens_gate, notes.strip()):
            raise KeyError(guest_id)
        self._changed()
        log.info("Guest pass changed: %s (%s), %s to %s%s", plate.display, name or "no name",
                 time.strftime("%d/%m %H:%M", time.localtime(start)),
                 time.strftime("%d/%m %H:%M", time.localtime(until)),
                 ", opens the gate" if opens_gate else "")
        self.sync(force=True)
        return next(g for g in self.list() if g["id"] == guest_id)

    def remove(self, guest_id: int) -> bool:
        ok = self.storage.delete_guest(guest_id)
        self._changed()
        self.sync(force=True)
        return ok

    def restore_as(self, kp: KnownPlate) -> None:
        """What a guest plate becomes when its pass ends (a read of it was corrected or
        confirmed while the pass is valid)."""
        with self._lock:
            if kp.plate.key in self._in_knowledge:
                self._in_knowledge[kp.plate.key] = kp
            else:
                self.knowledge.add_known(kp)

    # ----------------------------------------------------------- matching
    def sync(self, force: bool = False, now: float | None = None) -> None:
        """Put the plates of valid passes among the plates the reads are matched against,
        and take ended ones out (at most every 20 s unless ``force``)."""
        now = time.time() if now is None else now
        if force:
            self._changed()
        with self._lock:
            if not force and now - self._synced < 20:
                return
            self._synced = now
            active = {g["key"]: g for g in self.active(now)}
            for key, g in active.items():
                existing = self.knowledge.known.get(key)
                if existing and existing.source in ("config", "user"):
                    continue  # already one of your cars
                if key not in self._in_knowledge:
                    self._in_knowledge[key] = existing
                    log.info("Guest pass for %s (%s) is now valid", g["display"], g["name"] or "guest")
                self.knowledge.add_known(KnownPlate(self.plate(g), g["name"] or "Guest", SOURCE))
            for key in [k for k in self._in_knowledge if k not in active]:
                before = self._in_knowledge.pop(key)
                current = self.knowledge.known.get(key)
                if current is not None and current.source == SOURCE:
                    if before is not None:
                        self.knowledge.add_known(before)  # back to what it was
                    else:  # stays a plate seen before, no longer trusted
                        self.knowledge.add_known(KnownPlate(current.plate, current.name, "learned"))
                log.info("Guest pass for %s ended", key)
