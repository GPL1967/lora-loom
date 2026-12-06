"""Duplikat-Erkennung (Meilenstein 2/3).

a) Exakte Duplikate über SHA-256 (beim Import bereits gehasht).
b) Beinahe-Duplikate über perzeptuelle Hashes (dHash/pHash).
c) Semantische Ähnlichkeit über Embeddings folgt in Meilenstein 3
   (Funktionen ``compute_embeddings`` / ``cluster_similar``).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import imagehash
from PIL import Image, ImageOps

from .project import Project

log = logging.getLogger(__name__)


def compute_hashes(path: str | Path) -> tuple[Optional[str], Optional[str]]:
    """Liefert (dhash, phash) als Hex-Strings; None bei Fehler."""
    try:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            img.thumbnail((256, 256))
            gray = img.convert("L")
            d = str(imagehash.dhash(gray, hash_size=8))
            p = str(imagehash.phash(gray, hash_size=8))
            return d, p
    except Exception as exc:  # noqa: BLE001
        log.warning("Hash-Berechnung fehlgeschlagen bei %s: %s", path, exc)
        return None, None


def hamming_distance(a: str, b: str) -> int:
    """Hamming-Distanz zweiter Hex-Hashes."""
    return imagehash.hex_to_hash(a) - imagehash.hex_to_hash(b)


def mark_exact_duplicates(project: Project) -> dict[str, int]:
    """Markiert exakte SHA-256-Duplikate.

    Pro Hash-Gruppe bleibt das Bild mit der höchsten Auflösung
    (Gleichstand: kleinster Pfad) als Vertreter; alle anderen bekommen
    Status ``auto_reject`` mit Grund ``duplicate``.
    Manuelle Entscheidungen (manual_override) werden nie überschrieben.
    """
    stats = {"groups": 0, "marked": 0}
    rows = project.conn.execute(
        """SELECT sha256 FROM images
           WHERE sha256 IS NOT NULL AND import_error IS NULL
           GROUP BY sha256 HAVING COUNT(*) > 1"""
    ).fetchall()
    stats["groups"] = len(rows)
    for r in rows:
        group = project.conn.execute(
            """SELECT id, path, width, height FROM images
               WHERE sha256 = ? AND import_error IS NULL""",
            (r["sha256"],),
        ).fetchall()
        # Vertreter: höchste Pixelzahl, dann alphabetisch erster Pfad
        group_sorted = sorted(
            group,
            key=lambda g: (-(g["width"] or 0) * (g["height"] or 0), g["path"]),
        )
        keeper = group_sorted[0]
        for row in group_sorted[1:]:
            existing = project.conn.execute(
                "SELECT manual_override FROM images WHERE id = ?",
                (row["id"],),
            ).fetchone()
            if existing["manual_override"]:
                continue  # manuelle Entscheidung hat Vorrang
            project.update_image(
                row["id"],
                status="auto_reject",
                reason_code="duplicate",
                reason_text=f"Exaktes Duplikat von {Path(keeper['path']).name}",
            )
            stats["marked"] += 1
    log.info("Exakte Duplikate: %d Gruppen, %d markiert",
             stats["groups"], stats["marked"])
    return stats


def find_near_duplicates(
    project: Project, hamming_threshold: int
) -> list[tuple[int, int, int]]:
    """Findet Beinahe-Duplikate per pHash.

    Gibt (id_a, id_b, distanz) für alle Paare mit Distanz <= Schwelle
    zurück (a < b, id_a ist der kleinere). Rein lesend; die Bewertung
    erfolgt in presort/clustering. Vergleich über Integer-XOR +
    Bitanzahl (schnell auch für tausende Bilder).
    """
    rows = project.conn.execute(
        """SELECT id, phash FROM images
           WHERE phash IS NOT NULL AND import_error IS NULL
           ORDER BY id"""
    ).fetchall()
    ints: list[tuple[int, int]] = []
    for r in rows:
        try:
            ints.append((r["id"], int(r["phash"], 16)))
        except ValueError:
            continue
    pairs: list[tuple[int, int, int]] = []
    for i in range(len(ints)):
        id_a, va = ints[i]
        for j in range(i + 1, len(ints)):
            id_b, vb = ints[j]
            dist = (va ^ vb).bit_count()
            if dist <= hamming_threshold:
                pairs.append((id_a, id_b, dist))
    return pairs