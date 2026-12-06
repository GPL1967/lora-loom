"""Gesamtentscheidung aus technischen Merkmalen (Meilenstein 2).

Zwei getrennte Schritte, damit Schwellwerte ohne Neuberechnung
änderbar bleiben:

1. ``compute_technical_features`` – teure Messung einmalig (Cache in DB)
2. ``apply_decision_rules`` – regelbasierte Statusvergabe aus den
   gespeicherten Merkmalen; jederzeit wiederholbar

Manuelle Entscheidungen (``manual_override``) haben immer Vorrang und
werden nie überschrieben.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Optional

from .dedupe import compute_hashes, mark_exact_duplicates
from .project import Project
from .quality import compute_metrics, is_upscale_suspect

log = logging.getLogger(__name__)


@dataclass
class Thresholds:
    """Alle Schwellwerte einer Bewertung ((Config + Preset + Slider))."""

    min_side_px: int = 512
    sharpness_threshold: float = 60.0
    sharpness_ref_side: int = 1024
    exposure_min: float = 15.0
    exposure_max: float = 240.0
    contrast_min: float = 12.0
    hamming_threshold: int = 6

    @classmethod
    def from_config(cls, cfg: dict, preset: str = "standard") -> "Thresholds":
        q = cfg.get("quality", {})
        nd = cfg.get("near_duplicate", {})
        t = cls(
            min_side_px=int(q.get("min_side_px", 512)),
            sharpness_threshold=float(q.get("sharpness_threshold", 60.0)),
            sharpness_ref_side=int(q.get("sharpness_ref_side", 1024)),
            exposure_min=float(q.get("exposure_min", 15)),
            exposure_max=float(q.get("exposure_max", 240)),
            contrast_min=float(q.get("contrast_min", 12)),
            hamming_threshold=int(nd.get("hamming_threshold", 6)),
        )
        if preset == "medical_strict":
            # Realismus/Dokumentation vor Ästhetik: strengere Messwerte
            t.min_side_px = max(t.min_side_px, 768)
            t.sharpness_threshold = t.sharpness_threshold * 1.3
            t.contrast_min = t.contrast_min * 1.2
        return t


def compute_technical_features(
    project: Project,
    thresholds: Thresholds,
    cancel_flag: Callable[[], bool] = lambda: False,
    job_id: Optional[int] = None,
    force: bool = False,
) -> dict[str, int]:
    """Misst Schärfe/Belichtung/Kontrast + perzeptuelle Hashes.

    Bereits gemessene Bilder (Schärfe nicht NULL) werden übersprungen,
    außer ``force=True``. Fehler pro Bild werden geloggt (vlm_error-Feld
    wird hier nicht genutzt; Fehler bleiben in import_error/reason_text).
    """
    stats = {"measured": 0, "skipped": 0, "errors": 0}
    rows = project.conn.execute(
        """SELECT id, path, sharpness, phash FROM images
           WHERE import_error IS NULL ORDER BY id"""
    ).fetchall()
    total = len(rows)
    for idx, row in enumerate(rows, start=1):
        if cancel_flag():
            log.info("Merkmals-Berechnung abgebrochen nach %d/%d", idx - 1, total)
            if job_id is not None:
                project.finish_job(job_id, "cancelled", "Abgebrochen")
            return stats
        if row["sharpness"] is not None and row["phash"] and not force:
            stats["skipped"] += 1
            continue
        try:
            metrics = compute_metrics(
                row["path"], ref_side=thresholds.sharpness_ref_side
            )
            if metrics is None:
                stats["errors"] += 1
                project.update_image(
                    row["id"], import_error="Merkmals-Berechnung fehlgeschlagen"
                )
                continue
            dhash, phash = compute_hashes(row["path"])
            project.update_image(
                row["id"],
                min_side=metrics.min_side,
                sharpness=metrics.sharpness,
                sharpness_center=metrics.sharpness_center,
                exposure_mean=metrics.exposure_mean,
                contrast=metrics.contrast,
                dhash=dhash,
                phash=phash,
            )
            stats["measured"] += 1
        except Exception as exc:  # noqa: BLE001 – Einzelbild-Fehler abfangen
            stats["errors"] += 1
            log.warning("Merkmals-Fehler bei %s: %s", row["path"], exc)
        if job_id is not None and idx % 5 == 0:
            project.job_progress(job_id, idx, f"{idx}/{total} gemessen")
    if job_id is not None:
        project.finish_job(
            job_id, "done",
            f"{stats['measured']} gemessen, {stats['skipped']} übersprungen, "
            f"{stats['errors']} Fehler",
        )
    return stats


def decide_for_image(row: Any, t: Thresholds) -> tuple[str, str, str]:
    """Regelbasierte Einzelentscheidung aus gespeicherten Merkmalen.

    Gibt ``(status, reason_code, reason_text)`` zurück.
    Reihenfolge: harte Ausschlussgründe → Unsicherheit → ok.
    """
    # NOCH NICHT GEMESSEN
    if row["sharpness"] is None:
        return "new", "not_measured", "Noch nicht technisch bewertet"

    # 1) Exakte Duplikate wurden bereits von mark_exact_duplicates gesetzt
    if row["reason_code"] == "duplicate" and not row["manual_override"]:
        return row["status"], row["reason_code"], row["reason_text"] or ""

    # 2) Auflösung
    if row["min_side"] is not None and row["min_side"] < t.min_side_px:
        return ("auto_reject", "low_resolution",
                f"Kürzeste Kante {row['min_side']}px < {t.min_side_px}px")

    # 3) Schärfe: Effektwert = MAX aus Gesamt- und Motivmitte-Schärfe.
    #    - Bokeh-Hintergrund + scharfes Motiv -> Mitte trägt, kein Reject
    #    - flache Bildmitte bei sonst scharfem Bild -> Gesamt trägt
    #    - nur wenn BEIDE niedrig sind, gilt das Bild als unscharf
    center = row["sharpness_center"]
    overall = row["sharpness"]
    candidates = [v for v in (overall, center) if v is not None]
    effective = max(candidates) if candidates else None
    if effective is not None:
        if effective < t.sharpness_threshold * 0.5:
            return ("auto_reject", "subject_blur",
                    f"Sehr unscharf (Score {effective:.0f})")
        if effective < t.sharpness_threshold * 0.8:
            return ("auto_review", "possibly_blurry",
                    f"Schärfe grenzwertig ({effective:.0f} vs. "
                    f"{t.sharpness_threshold:.0f})")

    # 4) Belichtung
    if row["exposure_mean"] is not None:
        if row["exposure_mean"] < t.exposure_min:
            return ("auto_review", "underexposed",
                    f"Sehr dunkel (Ø {row['exposure_mean']:.0f})")
        if row["exposure_mean"] > t.exposure_max:
            return ("auto_review", "overexposed",
                    f"Sehr hell (Ø {row['exposure_mean']:.0f})")

    # 5) Kontrast
    if row["contrast"] is not None and row["contrast"] < t.contrast_min:
        return ("auto_review", "low_contrast",
                f"Kontrast niedrig ({row['contrast']:.1f})")

    # 6) Upscaling-Verdacht (nur Hinweis, kein Ausschluss)
    if is_upscale_suspect(
        row["min_side"] or 0, overall or 0.0,
        ref_side=t.sharpness_ref_side,
    ):
        return ("auto_review", "upscale_suspect",
                "Vermutetes Upscaling (viele Pixel, wenig Details)")

    return "auto_keep", "technical_ok", "Alle technischen Prüfungen bestanden"


def apply_decision_rules(
    project: Project,
    thresholds: Thresholds,
    cancel_flag: Callable[[], bool] = lambda: False,
    job_id: Optional[int] = None,
) -> dict[str, int]:
    """Wendet die Regeln auf alle Bilder an (ohne Neuberechnung).

    Manuelle Overrides bleiben unangetastet.
    """
    stats = {"keep": 0, "reject": 0, "review": 0, "new": 0, "skipped_manual": 0}
    rows = project.conn.execute(
        """SELECT id, status, reason_code, reason_text, manual_override,
                  min_side, sharpness, sharpness_center, exposure_mean,
                  contrast
           FROM images WHERE import_error IS NULL"""
    ).fetchall()
    for row in rows:
        if cancel_flag():
            if job_id is not None:
                project.finish_job(job_id, "cancelled", "Abgebrochen")
            return stats
        if row["manual_override"]:
            stats["skipped_manual"] += 1
            continue
        status, code, text = decide_for_image(row, thresholds)
        project.update_image(
            row["id"], status=status, reason_code=code, reason_text=text
        )
        key = {"auto_keep": "keep", "auto_reject": "reject",
               "auto_review": "review"}.get(status, "new")
        stats[key] += 1
    if job_id is not None:
        project.finish_job(job_id, "done", str(stats))
    return stats


def run_technical_presort(
    project: Project,
    cfg: dict,
    cancel_flag: Callable[[], bool] = lambda: False,
    job_id: Optional[int] = None,
) -> dict[str, Any]:
    """Komplettlauf: Messung (Cache-aware) → Duplikate → Regeln."""
    thresholds = Thresholds.from_config(cfg, project.preset)
    # Projekt-Override (Slider) hat Vorrang vor Config/Preset
    overrides = project.get_setting("thresholds", None)
    if overrides:
        for k, v in overrides.items():
            if hasattr(thresholds, k) and v is not None:
                setattr(thresholds, k, type(getattr(thresholds, k))(v))
    meas = compute_technical_features(project, thresholds, cancel_flag, job_id)
    dup = mark_exact_duplicates(project)
    decisions = apply_decision_rules(project, thresholds, cancel_flag, None)
    return {"measured": meas, "duplicates": dup, "decisions": decisions,
            "thresholds": thresholds.__dict__}