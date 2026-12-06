"""Tab 3: Sichtung (Kernstück, Meilenstein 5).

Galerie mit Badge-Thumbnails, Filter/Sortierung, Cluster-Ansicht,
Detailansicht (Metriken, VLM-Begründung, 100%-Crop), Batch-Aktionen,
manuelle Overrides und Abdeckungs-Statistik.

Hinweis Tastaturkürzel: Gradio 6 bietet keine stabilen globalen
Tastatur-Events für Galerien; stattdessen gibt es große Buttons
(Behalten/Verwerfen) direkt in der Detailansicht (siehe README,
Abschnitt „Annahmen").
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import gradio as gr

from core import review
from core.jobs import JobRunner
from core.project import Project
from ui.i18n import I18N

log = logging.getLogger(__name__)

STATUS_OPTIONS = [
    "auto_keep", "auto_reject", "auto_review", "new",
    "manual_keep", "manual_reject",
]

# (label, value) tuples: Gradio-Dropdowns koennen I18N-Objekte in den
# Choices NICHT darstellen (es würden rohe Marker zeigen), deshalb hier
# bewusst plain strings; das value ist der Sortier-Key für
# core.review.filter_images und bleibt sprachunabhängig.
SORT_OPTIONS = [
    ("Import order", "id"),
    ("Filename", "dateiname"),
    ("Sharpness (best first)", "schärfe"),
    ("Sharpness (worst first)", "schärfe_asc"),
    ("VLM score (best first)", "score"),
    ("Resolution (largest first)", "auflösung"),
    ("Cluster", "cluster"),
]


def _fmt(value: Any) -> str:
    """Kompakte Formatierung für Messwerte."""
    if value is None:
        return "?"
    try:
        return f"{float(value):.1f}"
    except (TypeError, ValueError):
        return str(value)


def _caption_for(row: Any) -> str:
    name = Path(row["path"]).name
    status = review.effective_status(row)
    parts = [name, status]
    if row["sharpness"] is not None:
        parts.append(f"Sharpness {row['sharpness']:.0f}")
    if row["vlm_json"]:
        try:
            v = json.loads(row["vlm_json"])
            parts.append(f"Score {v.get('quality_score', '?')}")
            code = row["reason_code"]
            if code:
                parts.append(str(code))
        except json.JSONDecodeError:
            pass
    if row["cluster_id"] is not None:
        parts.append(f"C{row['cluster_id']}")
    return " · ".join(parts)


def _build_gallery(project: Optional[Project], rows: list[Any]):
    values: list[tuple[str, str]] = []
    ids: list[int] = []
    for r in rows:
        thumb = review.make_badge_thumb(project, r)
        values.append((thumb, _caption_for(r)))
        ids.append(r["id"])
    return values, ids


def _detail_views(project: Optional[Project], row: Optional[Any]):
    """Großansicht, Metriken, VLM-Begründung, 100%-Crop."""
    if project is None or row is None:
        return "", "", "", ""
    metrics = (
        f"**{Path(row['path']).name}**\n\n"
        f"- Status: {review.effective_status(row)} "
        f"(Reason: `{row['reason_code'] or '–'}`)\n"
        f"- Override: {row['manual_override'] or '–'}\n"
        f"- Resolution: {row['width']}×{row['height']} "
        f"(shortest edge {row['min_side'] or '?'})\n"
        f"- Sharpness: {_fmt(row['sharpness'])} "
        f"(center: {_fmt(row['sharpness_center'])})\n"
        f"- Exposure avg: {_fmt(row['exposure_mean'])} · "
        f"Contrast: {_fmt(row['contrast'])}\n"
        f"- Cluster: {row['cluster_id'] if row['cluster_id'] is not None else '–'}\n"
        f"- Path: `{row['path']}`"
    )
    vlm_md = "_No VLM rating._"
    if row["vlm_json"]:
        try:
            v = json.loads(row["vlm_json"])
            vlm_md = "**VLM rating:**\n\n```json\n" + json.dumps(
                v, ensure_ascii=False, indent=2) + "\n```"
        except json.JSONDecodeError:
            vlm_md = f"_VLM raw response (unparseable):_ `{row['vlm_json'][:200]}`"
    elif row["vlm_error"]:
        vlm_md = f"_VLM error:_ `{row['vlm_error']}`"
    crop = review.make_center_crop(project, row)
    # Original nur ueber die Cache-Kopie anzeigen (Gradio-Sicherheit)
    return review.preview_path(project, row), metrics, vlm_md, crop


def build_review_tab(runner: JobRunner) -> dict[str, Any]:
    """Baut den Sichtsungs-Tab (innerhalb eines gr.Tab-Kontexts)."""
    with gr.Row():
        status_filter = gr.CheckboxGroup(
            choices=STATUS_OPTIONS, value=[],
            label=I18N("label_status_filter"),
        )
        reason_filter = gr.Dropdown(
            choices=[], multiselect=True, label=I18N("label_reason_filter"),
            value=[], allow_custom_value=False,
        )
        search_box = gr.Textbox(label=I18N("label_search"))
        sort_dd = gr.Dropdown(
            choices=SORT_OPTIONS, value="id", label=I18N("label_sort"),
        )
        cluster_dd = gr.Dropdown(choices=[], label=I18N("label_cluster"),
                                 value=None)
    refresh_btn = gr.Button(I18N("btn_refresh_list"), variant="primary")

    gallery = gr.Gallery(
        label=I18N("label_gallery_review"),
        columns=6, height=460, object_fit="contain",
    )
    stats_md = gr.Markdown(I18N("md_no_data"))
    filtered_ids = gr.State([])

    with gr.Row():
        with gr.Column(scale=2):
            detail_img = gr.Image(label=I18N("label_detail"),
                                  type="filepath", height=360)
            crop_img = gr.Image(label=I18N("label_crop"),
                                type="filepath", height=240)
        with gr.Column(scale=1):
            metrics_md = gr.Markdown(I18N("md_click_image"))
            vlm_md = gr.Markdown("")

    with gr.Row():
        keep_btn = gr.Button(I18N("btn_keep"), variant="primary")
        reject_btn = gr.Button(I18N("btn_reject"), variant="stop")
        auto_btn = gr.Button(I18N("btn_auto"))
        rep_btn = gr.Button(I18N("btn_representative"))

    with gr.Row():
        batch_keep_btn = gr.Button(I18N("btn_batch_keep"))
        batch_reject_btn = gr.Button(I18N("btn_batch_reject"))
        confirm_rejects_btn = gr.Button(I18N("btn_confirm_rejects"))
        reject_dups_btn = gr.Button(I18N("btn_reject_dups"))
    action_md = gr.Markdown("")

    with gr.Row():
        confirm_selection_btn = gr.Button(
            I18N("btn_confirm_selection"),
            variant="primary",
        )
    confirmed_md = gr.Markdown("")

    # ---------------- Callbacks ----------------

    def current():
        return runner.current_project()

    def refresh_filters():
        project = current()
        if project is None:
            return (gr.update(choices=[]), gr.update(choices=[]),
                    "No project loaded.", gr.update(choices=[]))
        return (
            gr.update(choices=review.reason_code_choices(project)),
            gr.update(choices=review.cluster_choices(project)),
            review.coverage_stats(project),
            gr.update(),
        )

    def apply_filter(statuses, reasons, search, sort, cluster_label):
        project = current()
        if project is None:
            # Galerie braucht eine LEERE LISTE (kein String!) — sonst
            # wirft Gradio einen ValueError.
            return ([], [], "No project loaded.", "", "", "")
        cluster_id = None
        if cluster_label:
            for label, cid in review.cluster_choices(project):
                if label == cluster_label:
                    cluster_id = cid
                    break
        rows = review.filter_images(
            project,
            statuses=statuses or None,
            reason_codes=reasons or None,
            search=search or "",
            sort=sort or "id",
            cluster_id=cluster_id,
        )
        values, ids = _build_gallery(project, rows)
        stats = review.coverage_stats(project)
        return ids, values, stats, "", "", ""

    def on_select(evt: gr.SelectData, ids: list[int]):
        project = current()
        if project is None or not ids:
            return ("", "", "", "")
        try:
            idx = evt.index
            if isinstance(idx, (list, tuple)):
                idx = idx[-1]
            row = project.conn.execute(
                "SELECT * FROM images WHERE id = ?", (ids[int(idx)],)
            ).fetchone()
        except (IndexError, TypeError, ValueError):
            row = None
        return _detail_views(project, row)

    # Wichtig (Gradio): gr.State-Werte werden bei einem Event nur mit
    # gesendet, wenn das State als Input ODER Output des Events deklariert
    # ist. Deshalb bekommen die Buttons detail_id_state/filtered_ids als
    # Argument — nie .value aus dem Server-Leben lesen.

    def on_keep(detail_id):
        project = current()
        if project is None:
            raise gr.Error("No project loaded.")
        # der Button wirkt auf das zuletzt angeklickte Bild (Auswahl)
        if not detail_id:
            raise gr.Error("No image selected (please click an image).")
        review.set_manual(project, int(detail_id), "keep")
        return _after_change("✓ Kept (manual)", detail_id)

    def on_reject(detail_id):
        project = current()
        if project is None:
            raise gr.Error("No project loaded.")
        if not detail_id:
            raise gr.Error("No image selected.")
        review.set_manual(project, int(detail_id), "reject")
        return _after_change("✗ Rejected (manual)", detail_id)

    def on_auto(detail_id):
        project = current()
        if project is None or not detail_id:
            raise gr.Error("No image selected.")
        review.set_manual(project, int(detail_id), None)
        return _after_change("Reset to auto", detail_id)

    def on_rep(detail_id):
        project = current()
        if project is None or not detail_id:
            raise gr.Error("No image selected.")
        row = project.conn.execute(
            "SELECT cluster_id FROM images WHERE id = ?",
            (int(detail_id),),
        ).fetchone()
        if not row or row["cluster_id"] is None:
            raise gr.Error("This image does not belong to any cluster.")
        review.swap_representative(project, row["cluster_id"],
                                   int(detail_id))
        return _after_change(
            f"Cluster {row['cluster_id']}: representative set."
        )

    def _after_change(msg: str, image_id=None):
        project = current()
        ids, values, stats = _apply_current_filters()
        detail = _detail_views(project, _row_by_id(project, image_id))
        return (ids, values, stats, *detail, msg)

    def _apply_current_filters():
        project = current()
        if project is None:
            return [], [], "No project loaded."
        rows = review.filter_images(
            project,
            statuses=status_filter.value or None,
            reason_codes=reason_filter.value or None,
            search=search_box.value or "",
            sort=sort_dd.value or "id",
            cluster_id=None,
        )
        values, ids = _build_gallery(project, rows)
        return ids, values, review.coverage_stats(project)

    def _row_by_id(project: Optional[Project], image_id):
        if project is None or not image_id:
            return None
        return project.conn.execute(
            "SELECT * FROM images WHERE id = ?", (int(image_id),)
        ).fetchone()

    def on_batch_keep(ids):
        """Batch auf die aktuell angezeigte (gefilterte) Liste."""
        project = current()
        if project is None:
            raise gr.Error("No project loaded.")
        ids = list(ids or [])
        if not ids:
            raise gr.Error("No images in the current view.")
        n = review.batch_override(project, ids, "keep")
        return _after_change(f"Kept {n} shown image(s) (manual)")

    def on_batch_reject(ids):
        project = current()
        if project is None:
            raise gr.Error("No project loaded.")
        ids = list(ids or [])
        if not ids:
            raise gr.Error("No images in the current view.")
        n = review.batch_override(project, ids, "reject")
        return _after_change(f"Rejected {n} shown image(s) (manual)")

    def on_confirm_rejects():
        project = current()
        if project is None:
            raise gr.Error("No project loaded.")
        n = review.confirm_auto_rejects(project)
        return _after_change(f"Confirmed {n} auto_reject image(s)")

    def on_reject_dups():
        project = current()
        if project is None:
            raise gr.Error("No project loaded.")
        n = review.reject_all_duplicates(project)
        return _after_change(f"Rejected {n} duplicate(s)")

    def on_confirm_selection():
        project = current()
        if project is None:
            raise gr.Error("No project loaded.")
        project.set_setting("selection_confirmed", True)
        kept = project.count_images(
            "WHERE status = 'auto_keep' OR manual_override = 'keep'"
        )
        return (f"✅ Selection confirmed ({kept} images kept). "
                "Continue to **Tab 4 · Captioning & Export**.")

    # Detail-ID mitführen (bei Auswahl merken)
    detail_id_state = gr.State(None)

    def on_select_with_id(evt: gr.SelectData, ids: list[int]):
        detail, detail_id = on_select(evt, ids), None
        try:
            idx = evt.index
            if isinstance(idx, (list, tuple)):
                idx = idx[-1]
            detail_id = ids[int(idx)]
        except (IndexError, TypeError, ValueError):
            pass
        return (*detail, detail_id)

    def load_all():
        """Beim Öffnen des Tabs: Filter-Choices + komplette Liste laden.

        Outputs: [reason_filter, cluster_dd, stats_md, sort_dd,
                  gallery, filtered_ids]
        """
        refresh = refresh_filters()   # (reason, cluster, stats, sort)
        data = apply_filter([], [], "", "id", None)  # (ids, values, ...)
        return refresh[0], refresh[1], refresh[2], refresh[3], \
            data[1], data[0]

    # ---------------- Verdrahtung ----------------
    refresh_btn.click(refresh_filters, None,
                      [reason_filter, cluster_dd, stats_md, sort_dd])
    for comp in (status_filter, reason_filter, search_box, sort_dd,
                 cluster_dd):
        comp.change(
            apply_filter,
            [status_filter, reason_filter, search_box, sort_dd, cluster_dd],
            [filtered_ids, gallery, stats_md, metrics_md, vlm_md,
             action_md],
        )
    search_box.submit(
        apply_filter,
        [status_filter, reason_filter, search_box, sort_dd, cluster_dd],
        [filtered_ids, gallery, stats_md, metrics_md, vlm_md, action_md],
    )
    gallery.select(
        on_select_with_id, [filtered_ids],
        [detail_img, metrics_md, vlm_md, crop_img, detail_id_state],
    )
    # detail_id_state bzw. filtered_ids MUSS als Input deklariert sein,
    # damit der State-Wert beim Event überhaupt beim Server ankommt.
    keep_btn.click(on_keep, [detail_id_state],
                   [filtered_ids, gallery, stats_md, detail_img,
                    metrics_md, vlm_md, crop_img, action_md])
    reject_btn.click(on_reject, [detail_id_state],
                     [filtered_ids, gallery, stats_md, detail_img,
                      metrics_md, vlm_md, crop_img, action_md])
    auto_btn.click(on_auto, [detail_id_state],
                   [filtered_ids, gallery, stats_md, detail_img,
                    metrics_md, vlm_md, crop_img, action_md])
    rep_btn.click(on_rep, [detail_id_state],
                  [filtered_ids, gallery, stats_md, detail_img,
                   metrics_md, vlm_md, crop_img, action_md])
    batch_keep_btn.click(on_batch_keep, [filtered_ids],
                         [filtered_ids, gallery, stats_md, detail_img,
                          metrics_md, vlm_md, crop_img, action_md])
    batch_reject_btn.click(on_batch_reject, [filtered_ids],
                           [filtered_ids, gallery, stats_md, detail_img,
                            metrics_md, vlm_md, crop_img, action_md])
    confirm_rejects_btn.click(on_confirm_rejects, None,
                              [filtered_ids, gallery, stats_md, detail_img,
                               metrics_md, vlm_md, crop_img, action_md])
    reject_dups_btn.click(on_reject_dups, None,
                          [filtered_ids, gallery, stats_md, detail_img,
                           metrics_md, vlm_md, crop_img, action_md])
    confirm_selection_btn.click(on_confirm_selection, None, confirmed_md)

    return dict(
        refresh_btn=refresh_btn,
        sync=refresh_filters,
        sync_outputs=[reason_filter, cluster_dd, stats_md, sort_dd],
        load_all=load_all,
        load_all_outputs=[reason_filter, cluster_dd, stats_md, sort_dd,
                          gallery, filtered_ids],
        gallery=gallery,
        stats_md=stats_md,
        on_confirm_selection=on_confirm_selection,
    )