"""SQLite persistence for reads, known plates and everything learned."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from pathlib import Path

from .emirate import FEATURE_VERSION, EmirateClassifier
from .learning import Knowledge, KnownPlate, align
from .uae_plates import UNKNOWN, Plate, parse_key

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS reads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    camera TEXT,
    event_id TEXT,
    raw_text TEXT,
    ocr_confidence REAL,
    emirate TEXT,
    code TEXT,
    number TEXT,
    confidence REAL,
    frames INTEGER,
    match_via TEXT,
    known_name TEXT,
    status TEXT NOT NULL DEFAULT 'auto',   -- auto | confirmed | corrected | rejected
    features TEXT,
    feature_version INTEGER,
    has_crop INTEGER DEFAULT 0,
    has_vehicle INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS reads_ts ON reads(ts);
CREATE INDEX IF NOT EXISTS reads_event ON reads(event_id);
CREATE INDEX IF NOT EXISTS reads_number ON reads(number);
CREATE TABLE IF NOT EXISTS known_plates (
    key TEXT PRIMARY KEY,
    emirate TEXT, code TEXT, number TEXT,
    name TEXT, source TEXT, added REAL
);
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT
);
CREATE TABLE IF NOT EXISTS aliases (
    raw TEXT PRIMARY KEY,
    emirate TEXT, code TEXT, number TEXT,
    count INTEGER DEFAULT 1, updated REAL
);
CREATE TABLE IF NOT EXISTS training_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL,
    emirate TEXT, code TEXT, number TEXT,
    source TEXT DEFAULT 'upload'          -- upload: a camera photo labelled in Training
);
CREATE TABLE IF NOT EXISTS guest_passes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    emirate TEXT, code TEXT, number TEXT,
    name TEXT, notes TEXT,
    start REAL, until REAL,                -- valid from .. to (epoch seconds)
    opens_gate INTEGER DEFAULT 1,
    created REAL
);
CREATE TABLE IF NOT EXISTS confusions (
    ocr_char TEXT, true_char TEXT, count INTEGER,
    PRIMARY KEY (ocr_char, true_char)
);
"""


# A read with the registered plate's details (model, colour, notes) when it is one of yours.
READ_SELECT = (
    "SELECT r.id,r.ts,r.camera,r.event_id,r.raw_text,r.ocr_confidence,r.emirate,r.code,"
    "r.number,r.confidence,r.frames,r.match_via,r.known_name,r.status,r.has_crop,"
    "r.has_vehicle,r.vehicle_colour,r.body_type,r.departed,r.looks_like,r.looks_score,"
    "k.make_model,k.colour AS plate_colour,k.notes,k.name AS plate_name,k.body_type AS plate_body "
    "FROM reads r LEFT JOIN known_plates k "
    "ON k.code=r.code AND k.number=r.number AND k.emirate=r.emirate")


class Storage:
    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self.crop_dir = self.data_dir / "crops"
        self.crop_dir.mkdir(parents=True, exist_ok=True)
        self.training_dir = self.data_dir / "training"
        self.training_dir.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.data_dir / "uae_lpr.db", check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._db.executescript(SCHEMA)
            self._migrate()
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.commit()

    # Columns added after the first release, created on older databases.
    ADDED_COLUMNS = {
        "reads": {"vehicle_colour": "TEXT", "body_type": "TEXT", "appearance": "BLOB",
                  "departed": "REAL", "looks_like": "TEXT", "looks_score": "REAL"},
        "known_plates": {"make_model": "TEXT", "colour": "TEXT", "notes": "TEXT", "body_type": "TEXT",
                         "open_gate": "INTEGER DEFAULT 0"},
    }

    def _migrate(self) -> None:
        for table, cols in self.ADDED_COLUMNS.items():
            have = {r[1] for r in self._db.execute(f"PRAGMA table_info({table})")}
            for col, kind in cols.items():
                if col not in have:
                    self._db.execute(f"ALTER TABLE {table} ADD COLUMN {col} {kind}")

    # ------------------------------------------------------------ helpers
    def _exec(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._db.execute(sql, args)
            self._db.commit()
            return cur

    def _query(self, sql: str, args: tuple = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._db.execute(sql, args).fetchall()]

    def crop_path(self, read_id: int, kind: str = "plate") -> Path:
        return self.crop_dir / f"{read_id}_{kind}.jpg"

    # -------------------------------------------------------------- reads
    def insert_read(self, **f) -> int:
        features = f.pop("features", None)
        crop = f.pop("crop_jpeg", None)
        vehicle = f.pop("vehicle_jpeg", None)
        f.setdefault("ts", time.time())
        f["features"] = json.dumps(features) if features else None
        f["feature_version"] = FEATURE_VERSION if features else None
        f["has_crop"] = int(bool(crop))
        f["has_vehicle"] = int(bool(vehicle))
        cols = ",".join(f)
        marks = ",".join("?" * len(f))
        read_id = self._exec(f"INSERT INTO reads ({cols}) VALUES ({marks})", tuple(f.values())).lastrowid
        if crop:
            self.crop_path(read_id, "plate").write_bytes(crop)
        if vehicle:
            self.crop_path(read_id, "vehicle").write_bytes(vehicle)
        return read_id

    def update_read(self, read_id: int, **f) -> None:
        if not f:
            return
        sets = ",".join(f"{k}=?" for k in f)
        self._exec(f"UPDATE reads SET {sets} WHERE id=?", (*f.values(), read_id))

    def read_details(self, read_id: int) -> dict | None:
        """One read as list_reads gives it (with your details for the plate)."""
        rows = self._query(READ_SELECT + " WHERE r.id=?", (read_id,))
        return rows[0] if rows else None

    def get_read(self, read_id: int) -> dict | None:
        rows = self._query("SELECT * FROM reads WHERE id=?", (read_id,))
        return rows[0] if rows else None

    def list_reads(self, status: str | None = None, camera: str | None = None,
                   search: str | None = None, limit: int = 50, offset: int = 0,
                   colour: str | None = None, emirate: str | None = None,
                   body: str | None = None) -> list[dict]:
        """Reads, newest first, with the registered plate's details (model,
        colour, notes) when the plate is one of yours. ``search`` matches the
        plate, the OCR text, the name, the car's colour and your details."""
        where, args = [], []
        if status == "review":
            where.append("r.status='auto'")
        elif status == "visits":  # every car that came: all reads but "not a plate"
            where.append("r.status!='rejected'")
        elif status:
            where.append("r.status=?")
            args.append(status)
        if camera:
            where.append("LOWER(r.camera)=LOWER(?)")  # Frigate names keep their case
            args.append(camera)
        if emirate:
            where.append("r.emirate=?")
            args.append(emirate)
        if body:
            # The body type you set for a plate wins over the detected one.
            where.append("COALESCE(NULLIF(k.body_type,''), r.body_type)=?")
            args.append(body)
        if colour:
            # The colour you entered for a plate wins over the measured one.
            where.append("LOWER(COALESCE(NULLIF(k.colour,''), r.vehicle_colour, '')) LIKE ?")
            args.append(f"%{colour.lower()}%")
        if search:
            where.append("(r.code||r.number LIKE ? OR r.raw_text LIKE ? OR r.known_name LIKE ? "
                         "OR r.vehicle_colour LIKE ? OR k.make_model LIKE ? OR k.colour LIKE ? "
                         "OR k.notes LIKE ? OR k.name LIKE ? OR r.body_type LIKE ? OR k.body_type LIKE ?)")
            s = f"%{search.upper().replace(' ', '')}%"
            t = f"%{search.strip()}%"
            args += [s, s, t, t, t, t, t, t, t, t]
        sql = READ_SELECT
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY r.ts DESC LIMIT ? OFFSET ?"
        return self._query(sql, (*args, limit, offset))

    def set_departed(self, event_id: str, ts: float) -> None:
        """When the car left: the end of its Frigate event."""
        self._exec("UPDATE reads SET departed=? WHERE event_id=? AND departed IS NULL", (ts, event_id))

    def visits(self, plate: Plate, before: float | None = None) -> dict:
        """How often this plate was seen (reads not rejected) and when it was last seen."""
        sql = ("SELECT COUNT(*) AS n, MAX(ts) AS last, MIN(ts) AS first FROM reads "
               "WHERE emirate=? AND code=? AND number=? AND status!='rejected'")
        args: list = [plate.emirate, plate.code, plate.number]
        if before is not None:
            sql += " AND ts<?"
            args.append(before)
        r = self._query(sql, tuple(args))[0]
        return {"visits": r["n"] or 0, "last": r["last"], "first": r["first"]}

    def appearance_samples(self) -> list[dict]:
        """Car fingerprints of reads you verified or that matched one of your plates exactly."""
        return self._query(
            "SELECT emirate, code, number, appearance FROM reads WHERE appearance IS NOT NULL "
            "AND (status IN ('confirmed','corrected') OR (status='auto' AND match_via IN ('exact','alias'))) "
            "ORDER BY ts")

    def vehicle_image(self, read_id: int):
        """The saved car picture of a read (BGR), or None."""
        import cv2
        import numpy as np

        path = self.crop_path(read_id, "vehicle")
        if not path.exists():
            return None
        return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)

    def backfill_vehicle_colours(self, measure, limit: int = 5000, busy=lambda: False) -> int:
        """Measure the car colour of reads saved before colours were measured.

        ``measure`` takes a BGR picture and returns a colour name or None. Reads
        with no usable colour (night pictures) get '' so they aren't measured again."""
        rows = self._query("SELECT id FROM reads WHERE has_vehicle=1 AND vehicle_colour IS NULL "
                           "ORDER BY ts DESC LIMIT ?", (limit,))
        done = 0
        for r in rows:
            img = self.vehicle_image(r["id"])
            colour = measure(img) if img is not None else None
            self.update_read(r["id"], vehicle_colour=colour or "")
            done += bool(colour)
            while busy():  # a car is being read: it comes first
                time.sleep(1)
        return done

    def reads_without_appearance(self, limit: int = 2000) -> list[dict]:
        """Reads with a car picture saved before body type and appearance were measured."""
        return self._query(
            "SELECT id, emirate, code, number, status, match_via FROM reads "
            "WHERE has_vehicle=1 AND appearance IS NULL ORDER BY ts DESC LIMIT ?", (limit,))

    def verified_reads(self) -> list[dict]:
        return self._query(
            "SELECT * FROM reads WHERE status IN ('confirmed','corrected') ORDER BY ts"
        )

    def delete_read(self, read_id: int) -> bool:
        if not self._query("SELECT id FROM reads WHERE id=?", (read_id,)):
            return False
        for kind in ("plate", "vehicle"):
            self.crop_path(read_id, kind).unlink(missing_ok=True)
        self._exec("DELETE FROM reads WHERE id=?", (read_id,))
        return True

    LOOK_SAMPLES = 30  # newest exact reads of each plate kept: the look of your cars

    def training_reads(self) -> list[dict]:
        """Reads that are OCR training data: the ones you confirmed or corrected, and the
        newest full reads of registered plates (their text is known to be right)."""
        return self._query(
            "SELECT * FROM reads WHERE has_crop=1 AND (status IN ('confirmed','corrected') OR id IN "
            "(SELECT id FROM (SELECT id, ROW_NUMBER() OVER (PARTITION BY emirate, code, number "
            "ORDER BY ts DESC) AS rn FROM reads WHERE status='auto' AND match_via IN ('exact','alias')"
            " AND has_crop=1) WHERE rn<=?)) ORDER BY ts", (self.LOOK_SAMPLES,))

    def _learning_ids(self) -> set[int]:
        """Unverified reads still learned from at each start: the newest exact (or alias)
        reads of each plate, which teach the look of your cars and the emirate designs."""
        return {r["id"] for r in self._query(
            "SELECT id FROM (SELECT id, ROW_NUMBER() OVER (PARTITION BY emirate, code, number "
            "ORDER BY ts DESC) AS rn FROM reads WHERE status='auto' "
            "AND match_via IN ('exact','alias')) WHERE rn<=?", (self.LOOK_SAMPLES,))}

    def purge(self, keep_days: int) -> int:
        """Delete old unverified reads (verified ones are training data; the newest exact
        reads of each plate are still learned from)."""
        cutoff = time.time() - keep_days * 86400
        keep = self._learning_ids()
        ids = [r["id"] for r in self._query(
            "SELECT id FROM reads WHERE ts<? AND status IN ('auto','rejected')", (cutoff,))
            if r["id"] not in keep]
        for rid in ids:
            for kind in ("plate", "vehicle"):
                self.crop_path(rid, kind).unlink(missing_ok=True)
        with self._lock:
            self._db.executemany("DELETE FROM reads WHERE id=?", [(i,) for i in ids])
            self._db.commit()
        return len(ids)

    # ------------------------------------------------------------ storage
    VERIFIED = ("confirmed", "corrected")

    def _file_size(self, path: Path) -> int:
        try:
            return path.stat().st_size
        except OSError:
            return 0

    def storage_usage(self) -> dict:
        """Disk used by saved pictures and the database, for the Storage panel."""
        plates = cars = size = 0
        for f in self.crop_dir.glob("*.jpg"):
            size += self._file_size(f)
            if f.stem.endswith("_vehicle"):
                cars += 1
            else:
                plates += 1
        db = sum(self._file_size(self.data_dir / n) for n in
                 ("uae_lpr.db", "uae_lpr.db-wal", "uae_lpr.db-shm"))
        row = self._query("SELECT COUNT(*) n, MIN(ts) oldest, "
                          "SUM(status IN ('confirmed','corrected')) verified FROM reads")[0]
        return {"plate_pictures": plates, "car_pictures": cars, "picture_bytes": size,
                "database_bytes": db, "reads": row["n"], "verified_reads": row["verified"] or 0,
                "oldest_read": row["oldest"]}

    def _my_cars_latest_pictures(self) -> set[int]:
        return {r["last_picture"] for r in self.list_known()
                if r["last_picture"] and r["source"] in ("config", "user")}

    def clear_pictures(self, older_than_days: float = 0, keep_verified: bool = True,
                       keep_my_cars: bool = True) -> dict:
        """Delete saved pictures; the reads and everything learned from them stay.

        ``older_than_days`` 0 means all. ``keep_verified`` keeps the plate pictures of
        reads you confirmed or corrected (the OCR training dataset); ``keep_my_cars`` keeps
        the latest picture of each of your cars (shown in My cars)."""
        sql = "SELECT id, status, has_crop, has_vehicle FROM reads WHERE (has_crop=1 OR has_vehicle=1)"
        args: tuple = ()
        if older_than_days:
            sql += " AND ts<?"
            args = (time.time() - float(older_than_days) * 86400,)
        keep_cars = self._my_cars_latest_pictures() if keep_my_cars else set()
        files = size = 0
        plate_ids, car_ids = [], []
        for r in self._query(sql, args):
            if r["has_crop"] and not (keep_verified and r["status"] in self.VERIFIED):
                plate_ids.append(r["id"])
            if r["has_vehicle"] and r["id"] not in keep_cars:
                car_ids.append(r["id"])
        for ids, kind in ((plate_ids, "plate"), (car_ids, "vehicle")):
            for rid in ids:
                path = self.crop_path(rid, kind)
                n = self._file_size(path)
                if path.exists():
                    path.unlink(missing_ok=True)
                    files += 1
                    size += n
        with self._lock:
            self._db.executemany("UPDATE reads SET has_crop=0 WHERE id=?", [(i,) for i in plate_ids])
            self._db.executemany("UPDATE reads SET has_vehicle=0 WHERE id=?", [(i,) for i in car_ids])
            self._db.commit()
        if not older_than_days:  # pictures left behind by reads deleted long ago
            have = {r["id"] for r in self._query("SELECT id FROM reads")}
            for f in self.crop_dir.glob("*.jpg"):
                rid = f.stem.split("_")[0]
                if not (rid.isdigit() and int(rid) in have):
                    size += self._file_size(f)
                    f.unlink(missing_ok=True)
                    files += 1
        return {"files": files, "bytes": size}

    def delete_reads(self, older_than_days: float = 0, include_verified: bool = False) -> dict:
        """Delete reads and their pictures. Reads the add-on learns from at each start
        (verified reads, and the newest exact reads of each plate) are kept unless asked."""
        sql, args = "SELECT id FROM reads WHERE 1=1", []
        if older_than_days:
            sql += " AND ts<?"
            args.append(time.time() - float(older_than_days) * 86400)
        if not include_verified:
            sql += " AND status NOT IN ('confirmed','corrected')"
        keep = set() if include_verified else self._learning_ids()
        ids = [r["id"] for r in self._query(sql, tuple(args)) if r["id"] not in keep]
        size = 0
        for rid in ids:
            for kind in ("plate", "vehicle"):
                path = self.crop_path(rid, kind)
                size += self._file_size(path)
                path.unlink(missing_ok=True)
        with self._lock:
            self._db.executemany("DELETE FROM reads WHERE id=?", [(i,) for i in ids])
            self._db.commit()
            if ids:  # give the space back to the disk
                self._db.execute("VACUUM")
                self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return {"reads": len(ids), "bytes": size}

    def stats(self) -> dict:
        by_status = {r["status"]: r["n"] for r in self._query(
            "SELECT status, COUNT(*) n FROM reads GROUP BY status")}
        reviewed = by_status.get("confirmed", 0) + by_status.get("corrected", 0)
        recent = self._query(
            "SELECT status FROM reads WHERE status IN ('confirmed','corrected') "
            "ORDER BY ts DESC LIMIT 100")
        recent_ok = sum(1 for r in recent if r["status"] == "confirmed")
        return {
            "reads_by_status": by_status,
            "reviewed": reviewed,
            "accuracy_all": round(by_status.get("confirmed", 0) / reviewed, 3) if reviewed else None,
            "accuracy_last_100": round(recent_ok / len(recent), 3) if recent else None,
        }

    # ------------------------------------------------------- known plates
    def save_known(self, kp: KnownPlate) -> None:
        p = kp.plate
        if p.emirate != UNKNOWN:
            self._exec("DELETE FROM known_plates WHERE key=?", (p.with_emirate(UNKNOWN).key,))
        self._exec(
            "INSERT INTO known_plates (key,emirate,code,number,name,source,added) VALUES (?,?,?,?,?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET name=COALESCE(NULLIF(excluded.name,''),known_plates.name), "
            "source=excluded.source",
            (p.key, p.emirate, p.code, p.number, kp.name, kp.source, time.time()),
        )

    def rename_known(self, key: str, name: str, source: str) -> None:
        self._exec("UPDATE known_plates SET name=?, source=? WHERE key=?", (name, source, key))

    def known_details(self, key: str) -> dict:
        rows = self._query("SELECT make_model, colour, notes, body_type FROM known_plates WHERE key=?", (key,))
        return rows[0] if rows else {}

    def set_known_details(self, key: str, make_model: str, colour: str, notes: str,
                          body_type: str | None = None) -> None:
        """Your details for a plate; ``body_type`` None keeps the one set before."""
        self._exec("UPDATE known_plates SET make_model=?, colour=?, notes=?, "
                   "body_type=COALESCE(?, body_type) WHERE key=?",
                   (make_model, colour, notes, body_type, key))

    # ------------------------------------------------------- training set
    def training_path(self, sample_id: int) -> Path:
        return self.training_dir / f"{int(sample_id)}.jpg"

    def add_training_sample(self, jpeg: bytes, emirate: str, code: str, number: str,
                            source: str = "upload") -> int:
        sid = self._exec("INSERT INTO training_samples (ts, emirate, code, number, source) "
                         "VALUES (?,?,?,?,?)", (time.time(), emirate, code, number, source)).lastrowid
        self.training_path(sid).write_bytes(jpeg)
        return sid

    def training_samples(self, limit: int | None = None, source: str | None = None) -> list[dict]:
        sql, args = "SELECT * FROM training_samples", []
        if source:
            sql, args = sql + " WHERE source=?", [source]
        sql += " ORDER BY id DESC" + (" LIMIT ?" if limit else "")
        return self._query(sql, tuple(args + ([limit] if limit else [])))

    def training_counts(self) -> dict[str, int]:
        return {r["source"]: r["n"] for r in self._query(
            "SELECT source, COUNT(*) n FROM training_samples GROUP BY source")}

    def update_training_sample(self, sample_id: int, was_source: str, **fields) -> bool:
        """Change a sample that is still from ``was_source``; False if it isn't (any more)."""
        cols = ", ".join(f"{k}=?" for k in fields)
        return bool(self._exec(f"UPDATE training_samples SET {cols} WHERE id=? AND source=?",
                               (*fields.values(), int(sample_id), was_source)).rowcount)

    def delete_training_source(self, sources: tuple[str, ...]) -> int:
        rows = self._query("SELECT id FROM training_samples WHERE source IN (%s)"
                           % ",".join("?" * len(sources)), sources)
        for r in rows:
            self.delete_training_sample(r["id"])
        return len(rows)

    def delete_training_sample(self, sample_id: int) -> bool:
        gone = self._exec("DELETE FROM training_samples WHERE id=?", (int(sample_id),)).rowcount
        self.training_path(sample_id).unlink(missing_ok=True)
        return bool(gone)

    def get_setting(self, key: str, default=None):
        """A setting saved from the panel (JSON), or ``default``."""
        rows = self._query("SELECT value FROM settings WHERE key=?", (key,))
        return json.loads(rows[0]["value"]) if rows else default

    def set_setting(self, key: str, value) -> None:
        self._exec("INSERT INTO settings (key, value) VALUES (?, ?) "
                   "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, json.dumps(value)))

    def set_open_gate(self, key: str, on: bool) -> bool:
        """Whether this (trusted) plate opens the gate."""
        return self._exec("UPDATE known_plates SET open_gate=? WHERE key=?",
                          (int(bool(on)), key)).rowcount > 0

    def gate_plates(self) -> set[str]:
        """Your trusted plates allowed to open the gate."""
        return {r["key"] for r in self._query(
            "SELECT key FROM known_plates WHERE open_gate=1 AND source IN ('config','user')")}

    # ------------------------------------------------------- guest passes
    def add_guest(self, plate: Plate, name: str, start: float, until: float,
                  opens_gate: bool = True, notes: str = "") -> int:
        return self._exec(
            "INSERT INTO guest_passes (emirate,code,number,name,notes,start,until,opens_gate,created) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (plate.emirate, plate.code, plate.number, name, notes, float(start), float(until),
             1 if opens_gate else 0, time.time())).lastrowid

    def list_guests(self, keep_expired_days: float = 30) -> list[dict]:
        """Guest passes, newest first; passes that ended more than ``keep_expired_days``
        ago are removed."""
        self._exec("DELETE FROM guest_passes WHERE until<?",
                   (time.time() - keep_expired_days * 86400,))
        return self._query("SELECT * FROM guest_passes ORDER BY start DESC, id DESC")

    def update_guest(self, guest_id: int, plate: Plate, name: str, start: float, until: float,
                     opens_gate: bool = True, notes: str = "") -> bool:
        return bool(self._exec(
            "UPDATE guest_passes SET emirate=?,code=?,number=?,name=?,notes=?,start=?,until=?,"
            "opens_gate=? WHERE id=?",
            (plate.emirate, plate.code, plate.number, name, notes, float(start), float(until),
             1 if opens_gate else 0, int(guest_id))).rowcount)

    def delete_guest(self, guest_id: int) -> bool:
        return bool(self._exec("DELETE FROM guest_passes WHERE id=?", (int(guest_id),)).rowcount)

    def delete_known(self, key: str) -> None:
        self._exec("DELETE FROM known_plates WHERE key=?", (key,))

    def list_known(self) -> list[dict]:
        """Your plates, with how often and when each was last seen, and its last visit
        (read id for the picture, arrival, departure and camera)."""
        same = ("r.emirate=k.emirate AND r.code=k.code AND r.number=k.number "
                "AND r.status!='rejected'")
        return self._query(
            "SELECT x.*, l.departed AS last_departed, l.camera AS last_camera FROM ("
            f"SELECT k.*, (SELECT COUNT(*) FROM reads r WHERE {same}) AS visits, "
            f"(SELECT MAX(ts) FROM reads r WHERE {same}) AS last_seen, "
            f"(SELECT r.id FROM reads r WHERE {same} ORDER BY r.ts DESC LIMIT 1) AS last_read, "
            f"(SELECT r.id FROM reads r WHERE {same} AND r.has_vehicle=1 ORDER BY r.ts DESC LIMIT 1) "
            "AS last_picture FROM known_plates k) x LEFT JOIN reads l ON l.id=x.last_read "
            "ORDER BY x.name, x.key")

    # ----------------------------------------------------------- learning
    def save_alias(self, raw: str, plate: Plate) -> None:
        self._exec(
            "INSERT INTO aliases (raw,emirate,code,number,count,updated) VALUES (?,?,?,?,1,?) "
            "ON CONFLICT(raw) DO UPDATE SET emirate=excluded.emirate, code=excluded.code, "
            "number=excluded.number, count=aliases.count+1, updated=excluded.updated",
            (raw, plate.emirate, plate.code, plate.number, time.time()),
        )

    def _forget_alias(self, raw: str, truth: Plate, count: int) -> None:
        """Undo a fix that taught "another car you know is this car" (its read was
        that car's exact plate), and the character lessons it added."""
        log.info("Forgetting a learned misread: %s is another car you know, not %s",
                 raw, truth.display)
        self._exec("DELETE FROM aliases WHERE raw=?", (raw,))
        for a, b in align(raw, truth.compact):
            self._exec("UPDATE confusions SET count=MAX(0, count-?) WHERE ocr_char=? AND true_char=?",
                       (count, a, b))

    def add_confusion(self, ocr_char: str, true_char: str, n: int = 1) -> None:
        self._exec(
            "INSERT INTO confusions VALUES (?,?,?) ON CONFLICT(ocr_char,true_char) "
            "DO UPDATE SET count=confusions.count+excluded.count",
            (ocr_char, true_char, n),
        )

    def load_into(self, knowledge: Knowledge, classifier: EmirateClassifier,
                  config_known: list[dict]) -> None:
        """Rebuild the in-memory learned state from disk + add-on options."""
        for item in config_known:
            plate = parse_key(str(item.get("plate", "")))
            if plate:
                kp = KnownPlate(plate, str(item.get("name", "")), "config")
                stored = self._query("SELECT name, source FROM known_plates WHERE key=?",
                                     (plate.key,))
                if stored and stored[0]["source"] == "user":
                    continue  # added or renamed in the UI: the UI's name wins
                knowledge.add_known(kp)
                self.save_known(kp)
        for r in self.list_known():
            knowledge.add_known(KnownPlate(Plate(r["code"], r["number"], r["emirate"]),
                                           r["name"] or "", r["source"]))
        for r in self._query("SELECT * FROM aliases"):
            truth = Plate(r["code"], r["number"], r["emirate"])
            if knowledge.is_other_known(r["raw"], truth):
                self._forget_alias(r["raw"], truth, int(r["count"] or 1))
                continue
            knowledge.add_alias(r["raw"], truth)
        for r in self._query("SELECT * FROM confusions"):
            knowledge.confusion.add(r["ocr_char"], r["true_char"], r["count"])
        for r in self._query(
            "SELECT emirate, features FROM reads WHERE features IS NOT NULL AND feature_version=? "
            "AND emirate!=? AND (status IN ('confirmed','corrected') OR match_via IN ('exact','alias'))",
            (FEATURE_VERSION, UNKNOWN),
        ):
            classifier.add(json.loads(r["features"]), r["emirate"])
