"""SQLite persistence for reads, known plates and everything learned."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

from .emirate import FEATURE_VERSION, EmirateClassifier
from .learning import Knowledge, KnownPlate
from .uae_plates import UNKNOWN, Plate, parse_key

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
CREATE TABLE IF NOT EXISTS known_plates (
    key TEXT PRIMARY KEY,
    emirate TEXT, code TEXT, number TEXT,
    name TEXT, source TEXT, added REAL
);
CREATE TABLE IF NOT EXISTS aliases (
    raw TEXT PRIMARY KEY,
    emirate TEXT, code TEXT, number TEXT,
    count INTEGER DEFAULT 1, updated REAL
);
CREATE TABLE IF NOT EXISTS confusions (
    ocr_char TEXT, true_char TEXT, count INTEGER,
    PRIMARY KEY (ocr_char, true_char)
);
"""


class Storage:
    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self.crop_dir = self.data_dir / "crops"
        self.crop_dir.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.data_dir / "uae_lpr.db", check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._db.executescript(SCHEMA)
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.commit()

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

    def get_read(self, read_id: int) -> dict | None:
        rows = self._query("SELECT * FROM reads WHERE id=?", (read_id,))
        return rows[0] if rows else None

    def list_reads(self, status: str | None = None, camera: str | None = None,
                   search: str | None = None, limit: int = 50, offset: int = 0) -> list[dict]:
        where, args = [], []
        if status == "review":
            where.append("status='auto'")
        elif status:
            where.append("status=?")
            args.append(status)
        if camera:
            where.append("camera=?")
            args.append(camera)
        if search:
            where.append("(code||number LIKE ? OR raw_text LIKE ? OR known_name LIKE ?)")
            s = f"%{search.upper().replace(' ', '')}%"
            args += [s, s, f"%{search}%"]
        sql = "SELECT id,ts,camera,event_id,raw_text,ocr_confidence,emirate,code,number,confidence," \
              "frames,match_via,known_name,status,has_crop,has_vehicle FROM reads"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY ts DESC LIMIT ? OFFSET ?"
        return self._query(sql, (*args, limit, offset))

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

    def purge(self, keep_days: int) -> int:
        """Delete old unverified reads (verified ones are training data)."""
        cutoff = time.time() - keep_days * 86400
        rows = self._query(
            "SELECT id FROM reads WHERE ts<? AND status IN ('auto','rejected')", (cutoff,)
        )
        for r in rows:
            for kind in ("plate", "vehicle"):
                self.crop_path(r["id"], kind).unlink(missing_ok=True)
        self._exec("DELETE FROM reads WHERE ts<? AND status IN ('auto','rejected')", (cutoff,))
        return len(rows)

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

    def delete_known(self, key: str) -> None:
        self._exec("DELETE FROM known_plates WHERE key=?", (key,))

    def list_known(self) -> list[dict]:
        return self._query("SELECT * FROM known_plates ORDER BY name, key")

    # ----------------------------------------------------------- learning
    def save_alias(self, raw: str, plate: Plate) -> None:
        self._exec(
            "INSERT INTO aliases (raw,emirate,code,number,count,updated) VALUES (?,?,?,?,1,?) "
            "ON CONFLICT(raw) DO UPDATE SET emirate=excluded.emirate, code=excluded.code, "
            "number=excluded.number, count=aliases.count+1, updated=excluded.updated",
            (raw, plate.emirate, plate.code, plate.number, time.time()),
        )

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
            knowledge.add_alias(r["raw"], Plate(r["code"], r["number"], r["emirate"]))
        for r in self._query("SELECT * FROM confusions"):
            knowledge.confusion.add(r["ocr_char"], r["true_char"], r["count"])
        for r in self._query(
            "SELECT emirate, features FROM reads WHERE features IS NOT NULL AND feature_version=? "
            "AND emirate!=? AND (status IN ('confirmed','corrected') OR match_via IN ('exact','alias'))",
            (FEATURE_VERSION, UNKNOWN),
        ):
            classifier.add(json.loads(r["features"]), r["emirate"])
