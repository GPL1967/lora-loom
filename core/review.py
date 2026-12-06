"""Sichtungs-Logik (Meilenstein 5) — testbar ohne Gradio.

Filter, Sortierung, Batch-Aktionen, Vertreter-Tausch, Coverage-Statistik
und Badge-Thumbnails. Die UI (ui/review_tab.py) baut nur noch Komponenten.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageDraw, ImageOps

from .project import Project

log = logging.getLogger(__name__)

#: Status -> Randfarbe für Badge-Thumbnails
STATUS_COLORS = {
    "auto_keep": (40, 167, 69),      # grün
    "auto_reject": (220, 53, 69),    # rot
    "auto_review": (255, 193, 7),    # gelb
    "new": (108, 117, 125),          # grau
}

BADGE_THUMB_MAX = 256
_BORDER = 6


def effective_status(row: Any) -> str:
    """Der für die Anzeige relevante Status (Override gewinnt)."""
    if row["manual_override"] == "keep":
        return "manual_keep"
    if row["manual_override"] == "reject":
        return "manual_reject"
    return row["status"] or "new"


def make_badge_thumb(project: Project, row: Any) -> str:
    """Thumbnail mit farbigem Statusrand (cached im Projektcache)."""
    src = row["thumb_path"] or row["path"]
    status = effective_status(row)
    color = STATUS_COLORS.get(
        "auto_keep" if status == "manual_keep" else
        "auto_reject" if status == "manual_reject" else status,
        (108, 117, 125),
    )
    dst_dir = Path(project.dir) / "cache" / "review"
    dst_dir.mkdir(parents=True, exist_ok=True)
    key = f"{row['id']}_{status}_{int(row['updated_at'] or 0)}"
    dst = dst_dir / f"{key}.jpg"
    if dst.exists():
        return str(dst)
    try:
        with Image.open(src) as img:
            img = ImageOps.exif_transpose(img)
            img.thumbnail((BADGE_THUMB_MAX, BADGE_THUMB_MAX))
            canvas = Image.new("RGB", (img.width + 2 * _BORDER,
                                       img.height + 2 * _BORDER), color)
            canvas.paste(img, (_BORDER, _BORDER))
            canvas.save(dst, "JPEG", quality=80)
        return str(dst)
    except Exception as exc:  # noqa: BLE001
        log.warning("Badge-Thumbnail fehlgeschlagen für %s: %s", src, exc)
        return ""


def preview_path(project: Project, row: Any) -> str:
    """Sicherheitskopie des Originals fuer die GUI-Anzeige.

    Gradio darf Dateien nur aus dem Arbeitsverzeichnis / Temp oder
    erlaubten Pfaden ausliefern; Quellbilder aus beliebigen Ordner
    (z. B. D:\\...) werden daher einmalig in den Projekt-Cache
    kopiert (Originale bleiben unveraendert).
    """
    import shutil

    dst_dir = Path(project.dir) / "cache" / "preview"
    dst_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(row["path"]).suffix.lower() or ".jpg"
    dst = dst_dir / f"{row['id']}{suffix}"
    if not dst.exists():
        try:
            shutil.copy2(row["path"], dst)
        except OSError as exc:  # noqa: BLE001
            log.warning("Preview-Kopie fehlgeschlagen fuer %s: %s",
                        row["path"], exc)
            return str(row["thumb_path"] or "")
    return str(dst)


def make_center_crop(project: Project, row: Any, crop_side: int = 512) -> str:
    """100%-Ausschnitt (Bildmitte) in voller Auflösung für den Schärfe-Check."""
    dst_dir = Path(project.dir) / "cache" / "crops"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / f"{row['id']}_crop.jpg"
    if dst.exists():
        return str(dst)
    try:
        with Image.open(row["path"]) as img:
            img = ImageOps.exif_transpose(img)
            w, h = img.size
            x0, y0 = max(0, (w - crop_side) // 2), max(0, (h - crop_side) // 2)
            crop = img.crop((x0, y0, min(w, x0 + crop_side),
                             min(h, y0 + crop_side)))
            crop.save(dst, "JPEG", quality=92)
        return str(dst)
    except Exception as exc:  # noqa: BLE001
        log.warning("Crop fehlgeschlagen für %s: %s", row["path"], exc)
        return ""


# ---------------- Filtern und Sortieren ----------------

def filter_images(
    project: Project,
    statuses: Optional[list[str]] = None,
    reason_codes: Optional[list[str]] = None,
    search: str = "",
    sort: str = "id",
    cluster_id: Optional[int] = None,
    limit: Optional[int] = None,
    offset: int = 0,
) -> list[Any]:
    """Gibt gefilterte+sortierte Bilder als DB-Zeilen zurück.

    Bilder mit Import-Fehler (kaputte Dateien) werden ausgeschlossen:
    sie werden in der Import-Tab-Fehlerliste gezeigt, nicht in der
    Sichtung (ihre Thumbnails existieren nicht).
    """
    where: list[str] = ["import_error IS NULL"]
    params: list[Any] = []
    if statuses:
        # manual_keep/manual_reject mitschlagen
        conds = []
        for s in statuses:
            if s == "manual_keep":
                conds.append("manual_override = 'keep'")
            elif s == "manual_reject":
                conds.append("manual_override = 'reject'")
            else:
                conds.append("status = ?")
                params.append(s)
        where.append("(" + " OR ".join(conds) + ")")
    if reason_codes:
        where.append(
            "reason_code IN (%s)" % ",".join("?" * len(reason_codes))
        )
        params.extend(reason_codes)
    if search.strip():
        where.append("path LIKE ?")
        params.append(f"%{search.strip()}%")
    if cluster_id is not None:
        where.append("cluster_id = ?")
        params.append(cluster_id)
    order_map = {
        "id": "id",
        "dateiname": "path",
        "schärfe": "sharpness DESC",
        "schärfe_asc": "sharpness",
        "score": "CAST(json_extract(vlm_json, '$.quality_score') "
                 "DESC NULLS LAST",  # SQLite: json_extract
        "auflösung": "(width * height) DESC",
        "cluster": "cluster_id",
    }
    order = order_map.get(sort, "id")
    if sort == "score":
        order = ("CAST(json_extract(vlm_json, '$.quality_score') AS REAL) "
                 "DESC NULLS LAST")
    sql = "SELECT * FROM images"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += f" ORDER BY {order}"
    if limit is not None:
        sql += f" LIMIT {int(limit)} OFFSET {int(offset)}"
    return project.conn.execute(sql, tuple(params)).fetchall()


def reason_code_choices(project: Project) -> list[str]:
    rows = project.conn.execute(
        "SELECT DISTINCT reason_code FROM images "
        "WHERE reason_code IS NOT NULL ORDER BY reason_code"
    ).fetchall()
    return [r["reason_code"] for r in rows]


def cluster_choices(project: Project) -> list[tuple[str, int]]:
    rows = project.conn.execute(
        "SELECT cluster_id, COUNT(*) AS n FROM images "
        "WHERE cluster_id IS NOT NULL GROUP BY cluster_id "
        "ORDER BY cluster_id"
    ).fetchall()
    return [(f"Cluster {r['cluster_id']} ({r['n']} Bilder)",
             r["cluster_id"]) for r in rows]


# ---------------- Batch-Aktionen ----------------

def batch_override(project: Project, image_ids: list[int],
                   override: Optional[str]) -> int:
    """Setzt manual_override ('keep'/'reject'/None) für mehrere Bilder."""
    n = 0
    for image_id in image_ids:
        project.update_image(image_id, manual_override=override)
        n += 1
    return n


def confirm_auto_rejects(project: Project) -> int:
    """Bestätigt alle auto_reject (ohne Override) manuell als reject."""
    rows = project.conn.execute(
        "SELECT id FROM images WHERE status = 'auto_reject' "
        "AND manual_override IS NULL"
    ).fetchall()
    for r in rows:
        project.update_image(r["id"], manual_override="reject")
    return len(rows)


def reject_all_duplicates(project: Project) -> int:
    rows = project.conn.execute(
        "SELECT id FROM images WHERE reason_code = 'duplicate' "
        "AND manual_override IS NULL"
    ).fetchall()
    for r in rows:
        project.update_image(r["id"], manual_override="reject")
    return len(rows)


def set_manual(project: Project, image_id: int,
               override: Optional[str]) -> None:
    """Einzelentscheidung: 'keep', 'reject' oder None (zurück auf auto)."""
    project.update_image(image_id, manual_override=override)


def swap_representative(project: Project, cluster_id: int,
                        new_rep_id: int) -> None:
    """Macht ein Cluster-Mitglied zum Vertreter.

    Der neue Vertreter bekommt manual_override='keep'; die übrigen
    Cluster-Mitglieder ohne manuelle Entscheidung werden auf
    auto_reject/redundant zurückgesetzt (außer sie sind selbst
    manuell gesetzt).
    """
    members = project.conn.execute(
        "SELECT id, manual_override FROM images WHERE cluster_id = ?",
        (cluster_id,),
    ).fetchall()
    for m in members:
        if m["id"] == new_rep_id:
            project.update_image(m["id"], manual_override="keep",
                                 status="auto_keep",
                                 reason_code="cluster_representative",
                                 reason_text=f"Vertreter von Cluster "
                                             f"{cluster_id} (manuell gewählt)")
        elif not m["manual_override"]:
            project.update_image(
                m["id"], status="auto_reject", reason_code="redundant",
                reason_text=f"Cluster {cluster_id}: anderer Vertreter gewählt",
            )


# ---------------- Statistik / Abdeckung ----------------

def _bar(fraction: float, width: int = 20) -> str:
    filled = int(round(fraction * width))
    return "█" * filled + "░" * (width - filled)


def coverage_stats(project: Project) -> str:
    """Markdown-Statistik: Status-Counts + Abdeckung nach Winkel/Shot-Typ
    und Körperteilen (nur behaltene Bilder, Abschnitt 1a)."""
    total = project.count_images()
    kept_rows = project.conn.execute(
        "SELECT vlm_json FROM images "
        "WHERE (status = 'auto_keep' OR manual_override = 'keep') "
        "AND vlm_json IS NOT NULL"
    ).fetchall()
    kept = [json.loads(r["vlm_json"]) for r in kept_rows]

    lines = [f"**Bilder gesamt:** {total} · **behalten:** {len(kept)}", ""]

    def counter(field: str) -> dict[str, int]:
        out: dict[str, int] = {}
        for v in kept:
            key = str(v.get(field, "?"))
            out[key] = out.get(key, 0) + 1
        return out

    n = max(len(kept), 1)
    for field, label in (("pose_or_angle", "Winkel"),
                         ("shot_type", "Bildausschnitt")):
        counts = counter(field)
        if not counts:
            continue
        lines.append(f"**{label}-Abdeckung:**")
        for k, c in sorted(counts.items(), key=lambda x: -x[1]):
            lines.append(f"- {k}: {_bar(c / n)} {c}")
        lines.append("")

    # Teile-Abdeckung (medical/Objekt): Liste je Modus
    mode = project.mode
    if mode == "object":
        parts_label = "Objektteil-Abdeckung"
        known_parts = [
            "Front", "Heck", "Seite_links", "Seite_rechts", "Innenraum",
            "Cockpit", "Räder", "Motorraum", "Detail_emblem",
            "Detail_scheinwerfer", "Detail_ruecklicht", "Gesamtansicht",
        ]
    else:
        parts_label = "Körperteil-Abdeckung"
        known_parts = [
            "Gesicht_front", "Gesicht_seitlich", "Ohren", "Haende",
            "Finger", "Arme", "Oberkoerper", "Beine", "Fuesse",
            "Hauttextur",
        ]
    part_counts: dict[str, int] = {}
    for v in kept:
        parts = v.get("body_parts_visible") or v.get(
            "object_parts_visible", []) or []
        for p in parts:
            part_counts[str(p)] = part_counts.get(str(p), 0) + 1
    if part_counts:
        lines.append(f"**{parts_label} (behaltele Bilder):**")
        for p in known_parts:
            c = part_counts.get(p, 0)
            mark = "⚠️ FEHLT" if c == 0 else f"{c}×"
            lines.append(f"- {p}: {mark}")
        extra = sorted(set(part_counts) - set(known_parts))
        for p in extra:
            lines.append(f"- {p}: {part_counts[p]}×")
    return "\n".join(lines)