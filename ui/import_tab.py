"""Tab 1: Projekt anlegen/laden, Bilder importieren, Galerie-Grundansicht."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import gradio as gr

from core.importer import import_folder
from core.jobs import JobRunner
from core.project import Project
from ui.i18n import I18N

log = logging.getLogger(__name__)


def list_projects(projects_dir: Path) -> list[str]:
    """Namen aller vorhandener Projektordner (mit project.db)."""
    if not projects_dir.exists():
        return []
    return sorted(
        p.name
        for p in projects_dir.iterdir()
        if p.is_dir() and (p / "project.db").exists()
    )


def gallery_page(
    project: Optional[Project], page: int, page_size: int
) -> tuple[list[tuple[str, str]], str, int]:
    """Liefert (Gallery-Werte, Statistiktext, neue Seitenzahl-Info)."""
    if project is None:
        return [], "No project loaded.", 0
    total = project.count_images()
    n_pages = max(1, (total + page_size - 1) // page_size)
    page = max(0, min(page, n_pages - 1))
    rows = project.query_images(
        order="id", limit=page_size, offset=page * page_size
    )
    values: list[tuple[str, str]] = []
    for r in rows:
        # Kaputte/fehlgeschlagene Importe haben kein Thumbnail und
        # wuerden die Galerie ungueltig machen — sie zaehlen nur in
        # der Statistik ("Importfehler").
        if r["import_error"] or not r["thumb_path"]:
            continue
        name = Path(r["path"]).name
        badge = r["manual_override"] or r["status"]
        values.append((r["thumb_path"], f"{name} · {badge}"))
    counts = {
        s: project.count_images("WHERE status = ?", (s,))
        for s in ("new", "auto_keep", "auto_reject", "auto_review")
    }
    manual_keep = project.count_images("WHERE manual_override = 'keep'")
    manual_reject = project.count_images("WHERE manual_override = 'reject'")
    errors = project.count_images("WHERE import_error IS NOT NULL")
    stats = (
        f"**Total:** {total} images\n\n"
        f"- new: {counts['new']}\n"
        f"- auto_keep: {counts['auto_keep']}\n"
        f"- auto_reject: {counts['auto_reject']}\n"
        f"- auto_review: {counts['auto_review']}\n"
        f"- manual keep/reject: {manual_keep}/{manual_reject}\n"
        f"- import errors: {errors}\n\n"
        f"Page {page + 1}/{n_pages}"
    )
    return values, stats, page


def _run_import(
    project: Project,
    folder: Path,
    include_optional: bool,
    cancel_flag: Any,
):
    """Wrapper für den JobRunner: legt den DB-Job an und importiert."""
    db_job = project.start_job("import", 0)
    return import_folder(
        project,
        folder,
        job_id=db_job,
        cancel_flag=cancel_flag,
        include_optional=include_optional,
    )


def build_import_tab(
    runner: JobRunner,
    projects_dir: Path,
) -> dict[str, Any]:
    """Baut den Import-Tab, verdrahtet Callbacks und gibt Komponenten zurück."""
    proj_dropdown = gr.Dropdown(
        choices=list_projects(projects_dir),
        label=I18N("label_load_project"),
        info=I18N("info_load_project"),
    )
    new_name = gr.Textbox(label=I18N("label_new_project"),
                          placeholder=I18N("placeholder_new_project"))
    mode_radio = gr.Radio(
        choices=["character", "style", "object"], value="character",
        label=I18N("label_mode"),
        info=I18N("info_mode"),
    )
    object_type_box = gr.Textbox(
        label=I18N("label_object_type"),
        placeholder=I18N("placeholder_object_type"),
        info=I18N("info_object_type"),
    )
    preset_radio = gr.Radio(
        choices=["standard", "medical_strict"], value="standard",
        label=I18N("label_preset"),
        info=I18N("info_preset"),
    )
    ref_images = gr.Textbox(
        label=I18N("label_ref_images"),
        placeholder=I18N("placeholder_ref_images"),
    )
    folder_box = gr.Textbox(label=I18N("label_folder"))
    optional_fmt = gr.Checkbox(
        label=I18N("label_optional_formats"), value=False
    )
    import_btn = gr.Button(I18N("btn_import_start"), variant="primary")
    cancel_btn = gr.Button(I18N("btn_import_cancel"))
    progress_md = gr.Markdown(I18N("md_no_job"))
    timer = gr.Timer(value=2.0, active=False)

    gallery = gr.Gallery(label=I18N("label_gallery_images"), columns=6,
                         height=480, object_fit="contain")
    stats_md = gr.Markdown(I18N("md_no_project"))
    prev_btn = gr.Button(I18N("btn_prev"))
    next_btn = gr.Button(I18N("btn_next"))
    page_size = gr.Slider(minimum=12, maximum=120, step=12, value=48,
                          label=I18N("label_page_size"))
    page_state = gr.State(0)
    project_state = gr.State(None)

    # ---------------- Callbacks ----------------

    def _resolve_project(name: str, mode: str, preset: str,
                         refs: str, object_type: str):
        """Lädt oder legt das Projekt an; liefert (project, mode, preset)."""
        name = (name or "").strip()
        if not name:
            return None, mode, preset
        project = Project(projects_dir / name)
        runner.set_project(project)
        if project.get_setting("mode") is None:  # erstes Mal
            project.set_setting("mode", mode)
            project.set_setting("preset", preset)
        else:
            mode, preset = project.mode, project.preset
        if refs.strip():
            project.set_setting(
                "reference_images",
                [s.strip() for s in refs.split(",") if s.strip()],
            )
        if mode == "object" and (object_type or "").strip():
            project.set_setting("object_type", object_type.strip())
        return project, mode, preset

    def on_load(proj_name: str, new_proj: str, mode: str, preset: str,
                refs: str, object_type: str):
        name = (new_proj or "").strip() or (proj_name or "").strip()
        if not name:
            raise gr.Error("Please enter a project name or select an existing one.")
        project, mode, preset = _resolve_project(name, mode, preset,
                                                 refs, object_type)
        values, stats, page = gallery_page(project, 0, int(48))
        return (
            project,
            f"✅ Project **{name}** loaded · Mode: **{mode}** · Preset: {preset}",
            gr.update(choices=list_projects(projects_dir), value=name),
            gr.update(value=mode),
            gr.update(value=preset),
            values,
            stats,
            0,
        )

    def on_import(folder: str, include_optional: bool,
                  project: Optional[Project], new_name: str,
                  mode: str, preset: str):
        # Projekt noch nicht geladen? Dann aus dem Namensfeld anlegen
        # (benutzerfreundlicher als ein separater "Load"-Schritt).
        if project is None:
            project, mode, preset = _resolve_project(
                new_name, mode, preset, "", ""
            )
        if project is None:
            raise gr.Error(
                "Please enter a project name first "
                "(field 'New Project (Name)')."
            )
        folder_path = Path((folder or "").strip())
        if not folder_path.is_dir():
            raise gr.Error(f"Folder not found: {folder_path}")
        ok, msg = runner.start(
            "import", _run_import,
            project=project, folder=folder_path,
            include_optional=include_optional,
        )
        # Timer nur während Jobs aktiv; Projekt-State mitliefern
        return gr.update(active=ok), project

    def on_cancel():
        return "Cancel requested …" if runner.cancel("import") \
            else "No import running."

    def poll_status():
        return runner.status_text("import")

    def on_paging_prev(project: Optional[Project], page: int, size: int):
        values, stats, new_page = gallery_page(
            project, (page or 0) - 1, int(size)
        )
        return values, stats, new_page

    def on_paging_next(project: Optional[Project], page: int, size: int):
        values, stats, new_page = gallery_page(
            project, (page or 0) + 1, int(size)
        )
        return values, stats, new_page

    def on_size_change(project: Optional[Project], page: int, size: int):
        values, stats, new_page = gallery_page(project, page, int(size))
        return values, stats, new_page

    # ---------------- Verdrahtung ----------------
    load_inputs = [proj_dropdown, new_name, mode_radio, preset_radio,
                   ref_images, object_type_box]
    proj_dropdown.change(
        on_load, load_inputs,
        [project_state, progress_md, proj_dropdown, mode_radio,
         preset_radio, gallery, stats_md, page_state],
    )
    new_name.submit(
        on_load, load_inputs,
        [project_state, progress_md, proj_dropdown, mode_radio,
         preset_radio, gallery, stats_md, page_state],
    )
    import_btn.click(
        on_import,
        [folder_box, optional_fmt, project_state, new_name,
         mode_radio, preset_radio],
        [timer, project_state],
    )
    cancel_btn.click(on_cancel, None, None)
    timer.tick(poll_status, None, progress_md)
    prev_btn.click(
        on_paging_prev, [project_state, page_state, page_size],
        [gallery, stats_md, page_state],
    )
    next_btn.click(
        on_paging_next, [project_state, page_state, page_size],
        [gallery, stats_md, page_state],
    )
    page_size.change(
        on_size_change, [project_state, page_state, page_size],
        [gallery, stats_md],
    )

    return dict(
        project_state=project_state,
        gallery=gallery,
        stats_md=stats_md,
        progress_md=progress_md,
    )