"""Export als Bild/`.txt`-Paare + Manifest (Meilenstein 7).

Nicht-destruktiv: Die Originalbilder werden nur gelesen/kopiert.
Optionen:
- unverändert kopieren ODER auf Zielauflösung skalieren
  (längste Kante oder Pixelzahl), JPEG q95 / PNG verlustfrei
- Umbenennen (laufende Nummer) oder Originalnamen behalten
- Kohya-Struktur ``export/<repeats>_<triggerwort>/``
- ``dataset_manifest.json`` mit Quellpfad, Hash, Status, Metriken,
  Caption und Einstellungen (Reproduzierbarkeit)
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from PIL import Image, ImageOps

from .captioning import CaptionSettings, kept_images, load_profiles
from .project import Project

log = logging.getLogger(__name__)


@dataclass
class ExportOptions:
    target_dir: str = ""
    scale_mode: str = "unveraendert"   # unveraendert | laengste_kante | pixelzahl
    target_side: int = 1024            # bei laengste_kante
    target_pixels: int = 1_000_000     # bei pixelzahl (z. B. 1024*1024)
    rename_mode: str = "original"      # original | nummer
    kohya_folder: bool = False
    kohya_repeats: int = 1
    include_without_caption: bool = False  # sonst Überspringen + Warnung
    jpeg_quality: int = 95


def _scaled_size(width: int, height: int, opts: ExportOptions) -> tuple[int, int]:
    if opts.scale_mode == "laengste_kante" and opts.target_side > 0:
        scale = opts.target_side / max(width, height)
        if scale < 1.0:
            return max(1, int(width * scale)), max(1, int(height * scale))
        return width, height
    if opts.scale_mode == "pixelzahl" and opts.target_pixels > 0:
        cur = width * height
        if cur > opts.target_pixels:
            scale = (opts.target_pixels / cur) ** 0.5
            return max(1, int(width * scale)), max(1, int(height * scale))
    return width, height


def export_dataset(
    project: Project,
    cfg: dict,
    settings: CaptionSettings,
    opts: ExportOptions,
    cancel_flag: Callable[[], bool] = lambda: False,
    job_id: Optional[int] = None,
) -> dict[str, Any]:
    """Erzeugt den Trainingsdatensatz. Gibt eine Zusammenfassung zurück."""
    profiles = load_profiles()
    profile = profiles.get(settings.profile, {})

    rows = kept_images(project)
    if not rows:
        raise ValueError("Keine behaltenen Bilder im Projekt.")

    # Zielordner
    if opts.target_dir.strip():
        target = Path(opts.target_dir.strip())
    else:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        target = Path(project.dir) / "export" / f"dataset_{stamp}"
    if opts.kohya_folder:
        trigger = settings.trigger.strip() or "dataset"
        target = target / f"{max(1, opts.kohya_repeats)}_{trigger}"
    target.mkdir(parents=True, exist_ok=True)

    caps = project.get_captions()
    manifest_entries: list[dict] = []
    exported = 0
    skipped_no_caption = 0
    errors = 0

    if job_id is not None:
        project.job_progress(job_id, 0, f"{len(rows)} Bilder zum Export")

    counter = 0
    for row in rows:
        if cancel_flag():
            if job_id is not None:
                project.finish_job(job_id, "cancelled", "Abgebrochen")
            break
        counter += 1
        src = Path(row["path"])
        cap_row = caps.get(row["id"])
        caption = (cap_row["text"] if cap_row else "") or ""
        if not caption.strip() and not opts.include_without_caption:
            skipped_no_caption += 1
            continue
        try:
            # Dateiendung/Umbenennung
            if opts.rename_mode == "nummer":
                stem = f"{counter:04d}"
            else:
                stem = src.stem
            dst_img = target / f"{stem}{src.suffix.lower()}"

            # Bild kopieren oder skalieren
            with Image.open(src) as img:
                img = ImageOps.exif_transpose(img)
                w, h = img.size
                nw, nh = _scaled_size(w, h, opts)
                if (nw, nh) != (w, h):
                    img = img.resize((nw, nh), Image.LANCZOS)
                fmt = src.suffix.lower().lstrip(".")
                if fmt in ("jpg", "jpeg"):
                    if img.mode not in ("RGB", "L"):
                        img = img.convert("RGB")
                    img.save(dst_img, "JPEG", quality=opts.jpeg_quality,
                             subsampling=0)
                elif fmt == "png":
                    img.save(dst_img, "PNG")
                else:
                    # webp/bmp/etc.: unverändert kopieren (kein Re-Encode)
                    shutil.copy2(src, dst_img)

            # Caption schreiben
            dst_txt = target / f"{stem}.txt"
            dst_txt.write_text(caption.strip() + "\n", encoding="utf-8")

            manifest_entries.append({
                "source_path": str(src),
                "sha256": row["sha256"],
                "status": row["status"],
                "manual_override": row["manual_override"],
                "metrics": {
                    "width": row["width"], "height": row["height"],
                    "sharpness": row["sharpness"],
                    "exposure_mean": row["exposure_mean"],
                    "contrast": row["contrast"],
                },
                "cluster_id": row["cluster_id"],
                "exported_as": str(dst_img.relative_to(target)),
                "caption": caption.strip(),
                "caption_warning": cap_row["warning"] if cap_row else None,
            })
            exported += 1
        except Exception as exc:  # noqa: BLE001 – Einzelbild abfangen
            errors += 1
            log.warning("Export-Fehler bei %s: %s", src, exc)
        if job_id is not None and counter % 10 == 0:
            project.job_progress(job_id, counter,
                                 f"{counter}/{len(rows)} exportiert")

    # Manifest
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "project": str(project.dir),
        "mode": project.mode,
        "preset": project.preset,
        "trigger_word": settings.trigger,
        "profile": settings.profile,
        "caption_settings": {
            "length": settings.length,
            "position": settings.position,
            "extra_hints": settings.extra_hints,
            "describe_fixed_features": settings.describe_fixed_features,
            "describe_style_words": settings.describe_style_words,
            "forbidden_words": settings.forbidden_words,
        },
        "export_options": opts.__dict__,
        "profile_export_defaults": profile.get("export", {}),
        "image_count": exported,
        "skipped_without_caption": skipped_no_caption,
        "errors": errors,
        "images": manifest_entries,
    }
    (target / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if job_id is not None:
        project.finish_job(
            job_id, "done",
            f"{exported} exportiert, {skipped_no_caption} ohne Caption "
            f"übersprungen, {errors} Fehler",
        )
    return {
        "target": str(target),
        "exported": exported,
        "skipped_no_caption": skipped_no_caption,
        "errors": errors,
    }