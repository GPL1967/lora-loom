"""Ordner-Scan, Hashing und Thumbnails (Meilenstein 1).

Nicht-destruktiv: Originalbilder werden nur gelesen.
Fortsetzbar: Bilder mit bekanntem Pfad+Größe werden übersprungen.
Einzelbild-Fehler werfen nicht, sondern werden pro Bild geloggt
(Spalte ``import_error``) und brechen den Lauf nicht ab.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from PIL import Image, ImageOps

from .project import Project

log = logging.getLogger(__name__)

#: Unterstützte Dateendungen (klein geschrieben)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
#: Optional, nur falls Pillow-Plugins (pillow-avif, pillow-jxl) vorhanden
OPTIONAL_EXTENSIONS = {".avif", ".jxl"}

THUMB_MAX_SIDE = 512
_CHUNK = 1024 * 1024


@dataclass
class ImportResult:
    """Ergebnis eines Importlaufs."""

    imported: int = 0
    skipped: int = 0
    errors: int = 0
    error_samples: list[str] = field(default_factory=list)


def sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _exif_orientation(img: Image.Image) -> int:
    try:
        return int(img.getexif().get(274, 1))  # 274 = Orientation
    except Exception:
        return 1


def make_thumbnail(
    src: Path, dst_dir: Path, sha: str
) -> tuple[Optional[Path], int, int, int]:
    """Erzeugt ein EXIF-korrigiertes JPEG-Thumbnail.

    Gibt ``(pfad oder None, breite, höhe, exif_orientation)`` zurück.
    """
    with Image.open(src) as img:
        orientation = _exif_orientation(img)
        width, height = img.size
        img = ImageOps.exif_transpose(img)  # Orientation anwenden
        img.thumbnail((THUMB_MAX_SIDE, THUMB_MAX_SIDE))
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / f"{sha[:16]}.jpg"
        img.save(dst, "JPEG", quality=85)
        return dst, width, height, orientation


def scan_folder(
    folder: str | Path,
    include_optional: bool = False,
) -> list[Path]:
    """Findet rekursiv alle Bilddateien (sortiert für reproduzierbare Reihenfolge)."""
    folder = Path(folder)
    exts = set(IMAGE_EXTENSIONS)
    if include_optional:
        exts |= OPTIONAL_EXTENSIONS
    files = [
        p
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.suffix.lower() in exts
    ]
    return files


def import_folder(
    project: Project,
    folder: str | Path,
    job_id: Optional[int] = None,
    cancel_flag: Callable[[], bool] = lambda: False,
    include_optional: bool = False,
) -> ImportResult:
    """Importiert alle Bilder eines Ordners in das Projekt.

    - bereits importierte Pfade (gleiche Größe) werden übersprungen (Resume)
    - Fehler pro Bild werden geloggt und in der DB markiert
    """
    result = ImportResult()
    files = scan_folder(folder, include_optional)
    total = len(files)
    if job_id is not None:
        project.job_progress(job_id, 0, f"{total} Bilder gefunden")

    thumb_dir = project.dir / "cache" / "thumbs"
    for idx, path in enumerate(files, start=1):
        if cancel_flag():
            if job_id is not None:
                project.finish_job(job_id, "cancelled", "Abgebrochen")
            log.info("Import abgebrochen nach %d/%d", idx - 1, total)
            return result
        try:
            stat = path.stat()
            existing = project.image_by_path(str(path))
            if (
                existing is not None
                and existing["filesize"] == stat.st_size
                and existing["import_error"] is None
            ):
                result.skipped += 1
            else:
                sha = sha256_of_file(path)
                dup = project.image_by_sha(sha)
                if dup is not None and dup["path"] != str(path):
                    # identischer Inhalt unter anderem Pfad: trotzdem
                    # erfassen, aber als exaktes Duplikat vormerken
                    pass  # Statusvergabe erfolgt in dedupe (Meilenstein 2)
                thumb, w, h, ori = make_thumbnail(path, thumb_dir, sha)
                project.insert_imported(
                    path=str(path),
                    sha256=sha,
                    width=w,
                    height=h,
                    filesize=stat.st_size,
                    fmt=path.suffix.lower().lstrip("."),
                    exif_orientation=ori,
                    thumb_path=str(thumb) if thumb else "",
                )
                result.imported += 1
        except Exception as exc:  # noqa: BLE001 – Einzelbild-Fehler abfangen
            result.errors += 1
            if len(result.error_samples) < 20:
                result.error_samples.append(f"{path}: {exc}")
            log.warning("Import-Fehler bei %s: %s", path, exc)
            try:
                project.mark_import_error(str(path), str(exc))
            except Exception:  # noqa: BLE001
                pass
        if job_id is not None and idx % 5 == 0:
            project.job_progress(
                job_id, idx, f"{idx}/{total} – {path.name}"
            )

    if job_id is not None:
        project.finish_job(
            job_id,
            "done",
            f"{result.imported} importiert, {result.skipped} übersprungen, "
            f"{result.errors} Fehler",
        )
    log.info(
        "Import fertig: %d neu, %d übersprungen, %d Fehler",
        result.imported, result.skipped, result.errors,
    )
    return result