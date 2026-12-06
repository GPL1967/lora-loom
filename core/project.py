"""Projektordner-Verwaltung und SQLite-Zugriff.

Ein Projekt ist ein Ordner mit::

    project.db      – alle Bilder, Metriken, Entscheidungen, Captions
    cache/          – Thumbnails und VLM-Antwort-Cache
    export/         – erzeugte Trainingsdatensätze
    logs/           – Projektlogs

Das Schema ist bewusst vollständig angelegt (alle Meilensteine),
damit spätere Phasen keine Migrationen brauchen.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

log = logging.getLogger(__name__)

# Zustände (Status-Spalte von `images`)
STATUS_NEW = "new"                # noch nicht bewertet
STATUS_AUTO_KEEP = "auto_keep"
STATUS_AUTO_REJECT = "auto_reject"
STATUS_AUTO_REVIEW = "auto_review"  # unsicher -> manuelle Prüfung


@dataclass
class ImageRow:
    """Zeile aus der Tabelle `images`."""

    id: int
    path: str
    sha256: Optional[str]
    status: str
    reason_code: Optional[str]
    manual_override: Optional[str]


_SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    path          TEXT NOT NULL UNIQUE,
    sha256        TEXT,
    width         INTEGER,
    height        INTEGER,
    filesize      INTEGER,
    format        TEXT,
    exif_orientation INTEGER DEFAULT 1,
    thumb_path    TEXT,
    -- Dedupe / Clustering
    dhash         TEXT,
    phash         TEXT,
    embedding     BLOB,
    cluster_id    INTEGER,
    -- Technische Qualität
    min_side      INTEGER,
    sharpness     REAL,
    sharpness_center REAL,
    exposure_mean REAL,
    contrast      REAL,
    -- Bewertung
    status        TEXT NOT NULL DEFAULT 'new',
    reason_code   TEXT,
    reason_text   TEXT,
    manual_override TEXT,          -- 'keep' / 'reject' / NULL
    vlm_json      TEXT,            -- Roh-JSON der VLM-Bewertung
    vlm_error     TEXT,
    import_error  TEXT,
    created_at    REAL NOT NULL,
    updated_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_images_sha   ON images(sha256);
CREATE INDEX IF NOT EXISTS idx_images_status ON images(status);
CREATE INDEX IF NOT EXISTS idx_images_cluster ON images(cluster_id);

CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    kind        TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'running',  -- running/done/cancelled/error
    total       INTEGER DEFAULT 0,
    done        INTEGER DEFAULT 0,
    message     TEXT,
    started_at  REAL NOT NULL,
    finished_at REAL
);

CREATE TABLE IF NOT EXISTS vlm_cache (
    cache_key TEXT PRIMARY KEY,
    response  TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS captions (
    image_id    INTEGER PRIMARY KEY REFERENCES images(id) ON DELETE CASCADE,
    text        TEXT NOT NULL DEFAULT '',
    manual_edit INTEGER NOT NULL DEFAULT 0,
    warning     TEXT
);
"""


class Project:
    """Kapselt einen Projektordner inkl. SQLite-Datenbank."""

    def __init__(self, project_dir: str | Path) -> None:
        self.dir = Path(project_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "cache").mkdir(exist_ok=True)
        (self.dir / "export").mkdir(exist_ok=True)
        (self.dir / "logs").mkdir(exist_ok=True)
        self.db_path = self.dir / "project.db"
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(
            str(self.db_path), check_same_thread=False, timeout=30
        )
        self.conn.row_factory = sqlite3.Row
        with self._lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.executescript(_SCHEMA)
            self.conn.commit()

    # ---------------- Einstellungen ----------------

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self._lock:
            row = self.conn.execute(
                "SELECT value FROM settings WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row["value"])
        except json.JSONDecodeError:
            return row["value"]

    def set_setting(self, key: str, value: Any) -> None:
        with self._lock:
            self.conn.execute(
                "INSERT INTO settings(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, json.dumps(value, ensure_ascii=False)),
            )
            self.conn.commit()

    @property
    def mode(self) -> str:
        """'character' oder 'style'."""
        return str(self.get_setting("mode", "character"))

    @property
    def preset(self) -> str:
        """'standard' oder 'medical_strict' (Qualitäts-Preset)."""
        return str(self.get_setting("preset", "standard"))

    # ---------------- Bilder ----------------

    def image_by_path(self, path: str) -> Optional[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM images WHERE path = ?", (str(path),)
        ).fetchone()

    def image_by_sha(self, sha: str) -> Optional[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM images WHERE sha256 = ? LIMIT 1", (sha,)
        ).fetchone()

    def insert_imported(
        self,
        path: str,
        sha256: str,
        width: int,
        height: int,
        filesize: int,
        fmt: str,
        exif_orientation: int,
        thumb_path: str,
    ) -> int:
        """Legt ein importiertes Bild an. Gibt die Bild-ID zurück."""
        now = time.time()
        with self._lock:
            cur = self.conn.execute(
                """INSERT INTO images
                   (path, sha256, width, height, filesize, format,
                    exif_orientation, thumb_path, status,
                    created_at, updated_at)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    str(path), sha256, width, height, filesize, fmt,
                    exif_orientation, thumb_path, STATUS_NEW, now, now,
                ),
            )
            self.conn.commit()
            return int(cur.lastrowid)

    def mark_import_error(self, path: str, message: str) -> None:
        now = time.time()
        with self._lock:
            self.conn.execute(
                """INSERT INTO images(path, status, import_error,
                                      created_at, updated_at)
                   VALUES(?,?,?,?,?)
                   ON CONFLICT(path) DO UPDATE SET
                     import_error = excluded.import_error,
                     updated_at = excluded.updated_at""",
                (str(path), STATUS_NEW, message, now, now),
            )
            self.conn.commit()

    def update_image(self, image_id: int, **fields: Any) -> None:
        """Setzt beliebige Spalten eines Bildes (whitelist-geprüft)."""
        allowed = {
            "sha256", "width", "height", "filesize", "format",
            "exif_orientation", "thumb_path", "dhash", "phash",
            "embedding", "cluster_id", "min_side", "sharpness",
            "sharpness_center", "exposure_mean", "contrast", "status",
            "reason_code", "reason_text", "manual_override", "vlm_json",
            "vlm_error", "import_error",
        }
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"Unbekannte Felder: {sorted(unknown)}")
        if not fields:
            return
        sets = ", ".join(f"{k} = ?" for k in fields)
        vals = list(fields.values()) + [time.time(), image_id]
        with self._lock:
            self.conn.execute(
                f"UPDATE images SET {sets}, updated_at = ? WHERE id = ?",
                vals,
            )
            self.conn.commit()

    def query_images(
        self,
        where: str = "",
        params: tuple = (),
        order: str = "id",
        limit: Optional[int] = None,
        offset: int = 0,
    ) -> list[sqlite3.Row]:
        sql = f"SELECT * FROM images {where} ORDER BY {order}"
        if limit is not None:
            sql += f" LIMIT {int(limit)} OFFSET {int(offset)}"
        return self.conn.execute(sql, params).fetchall()

    def count_images(self, where: str = "", params: tuple = ()) -> int:
        row = self.conn.execute(
            f"SELECT COUNT(*) AS n FROM images {where}", params
        ).fetchone()
        return int(row["n"])

    def commit(self) -> None:
        with self._lock:
            self.conn.commit()

    # ---------------- Jobs ----------------

    def start_job(self, kind: str, total: int = 0) -> int:
        with self._lock:
            cur = self.conn.execute(
                "INSERT INTO jobs(kind, status, total, started_at) "
                "VALUES(?, 'running', ?, ?)",
                (kind, total, time.time()),
            )
            self.conn.commit()
            return int(cur.lastrowid)

    def job_progress(self, job_id: int, done: int, message: str = "") -> None:
        with self._lock:
            self.conn.execute(
                "UPDATE jobs SET done = ?, message = ? WHERE id = ?",
                (done, message, job_id),
            )
            self.conn.commit()

    def finish_job(
        self, job_id: int, status: str = "done", message: str = ""
    ) -> None:
        with self._lock:
            self.conn.execute(
                "UPDATE jobs SET status = ?, message = ?, finished_at = ? "
                "WHERE id = ?",
                (status, message, time.time(), job_id),
            )
            self.conn.commit()

    # ---------------- VLM-Cache ----------------

    def vlm_cache_get(self, key: str) -> Optional[str]:
        with self._lock:
            row = self.conn.execute(
                "SELECT response FROM vlm_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
            return row["response"] if row else None

    def vlm_cache_put(self, key: str, response: str) -> None:
        with self._lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO vlm_cache(cache_key, response, "
                "created_at) VALUES(?,?,?)",
                (key, response, time.time()),
            )
            self.conn.commit()

    # ---------------- Captions ----------------

    def set_caption(self, image_id: int, text: str, warning: str = "") -> None:
        with self._lock:
            self.conn.execute(
                """INSERT INTO captions(image_id, text, warning)
                   VALUES(?,?,?)
                   ON CONFLICT(image_id) DO UPDATE SET
                     text = excluded.text, warning = excluded.warning""",
                (image_id, text, warning),
            )
            self.conn.commit()

    def get_captions(self) -> dict[int, sqlite3.Row]:
        rows = self.conn.execute("SELECT * FROM captions").fetchall()
        return {r["image_id"]: r for r in rows}

    def close(self) -> None:
        with self._lock:
            self.conn.commit()
            self.conn.close()