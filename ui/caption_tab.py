"""Tab 4 (Teil 1): Captioning — Einstellungen, Vorschau, Batch, Editor.

Der Export-Teil (Meilenstein 7) folgt im selben Tab.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import gradio as gr

from core.captioning import (
    CaptionSettings,
    kept_images,
    load_profiles,
    preview_captions,
    run_caption_batch,
    validate_trigger,
)
from core.export import ExportOptions, export_dataset
from core.jobs import JobRunner
from core.project import Project
from core.review import preview_path
from ui.i18n import I18N

log = logging.getLogger(__name__)


def _settings_from_ui(trigger, profile, length, position, extra,
                      describe_fixed, describe_style, forbidden) -> CaptionSettings:
    return CaptionSettings(
        trigger=(trigger or "").strip(),
        profile=profile or "krea2",
        length=length or "mittel",
        position=position or "anfang",
        extra_hints=extra or "",
        describe_fixed_features=bool(describe_fixed),
        describe_style_words=bool(describe_style),
        forbidden_words=[w.strip() for w in (forbidden or "").split(",")
                         if w.strip()],
    )


def _run_caption_batch_job(project: Project, cfg: dict,
                           settings: CaptionSettings, cancel_flag: Any,
                           force: bool):
    db_job = project.start_job("caption", 0)
    stats = run_caption_batch(project, cfg, settings, cancel_flag,
                              db_job, force=force)
    return stats


def _run_export_job(project: Project, cfg: dict, settings: CaptionSettings,
                    opts: ExportOptions, cancel_flag: Any):
    db_job = project.start_job("export", 0)
    result = export_dataset(project, cfg, settings, opts, cancel_flag,
                            db_job)
    return result


def build_caption_tab(runner: JobRunner, cfg: dict) -> dict[str, Any]:
    profiles = load_profiles()

    # ---------------- Einstellungen ----------------
    with gr.Row():
        with gr.Column():
            trigger_box = gr.Textbox(
                label=I18N("label_trigger"),
                placeholder=I18N("placeholder_trigger"),
                info=I18N("info_trigger"),
            )
            trigger_warn_md = gr.Markdown("")
            profile_dd = gr.Dropdown(
                # Profile names are logic keys — not translated.
                choices=sorted(profiles.keys()),
                value="krea2",
                label=I18N("label_profile"),
                info=I18N("info_profile"),
            )
            profile_info_md = gr.Markdown("")
        with gr.Column():
            # Choice values below are logic keys (saved to project
            # settings) — not translated.
            length_radio = gr.Radio(
                choices=["kurz", "mittel", "lang"], value="mittel",
                label=I18N("label_caption_length"),
            )
            position_radio = gr.Radio(
                choices=["anfang", "ende"], value="anfang",
                label=I18N("label_trigger_position"),
            )
            extra_box = gr.Textbox(
                label=I18N("label_extra"),
                placeholder=I18N("placeholder_extra"),
            )
            describe_fixed_cb = gr.Checkbox(
                label=I18N("label_describe_fixed"),
                value=False,
            )
            describe_style_cb = gr.Checkbox(
                label=I18N("label_describe_style"), value=False,
            )
            forbidden_box = gr.Textbox(
                label=I18N("label_forbidden"),
                placeholder=I18N("placeholder_forbidden"),
            )
            save_btn = gr.Button(I18N("btn_save_caption_settings"))
            saved_md = gr.Markdown("")

    with gr.Row():
        preview_btn = gr.Button(I18N("btn_preview"))
        batch_btn = gr.Button(I18N("btn_batch"), variant="primary")
        force_cb = gr.Checkbox(label=I18N("label_force"), value=False)
        cancel_btn = gr.Button(I18N("btn_cancel"))
    progress_md = gr.Markdown(I18N("md_no_job"))
    timer = gr.Timer(value=2.0, active=False)
    preview_md = gr.Markdown("")

    # ---------------- Editor ----------------
    gr.Markdown(I18N("md_editor_heading"))
    with gr.Row():
        editor_img = gr.Image(label=I18N("label_image"), type="filepath",
                              height=320)
        with gr.Column():
            editor_caption = gr.Textbox(
                label=I18N("label_caption"), lines=6,
            )
            editor_warn_md = gr.Markdown("")
            with gr.Row():
                prev_btn = gr.Button(I18N("btn_previous"))
                next_btn = gr.Button(I18N("btn_next_caption"))
                regen_btn = gr.Button(I18N("btn_regen"))
            editor_pos_md = gr.Markdown("")
    with gr.Row():
        search_box = gr.Textbox(label=I18N("label_search_captions"))
        replace_box = gr.Textbox(label=I18N("label_replace_with"))
        replace_all_btn = gr.Button(I18N("btn_replace_apply"))
        replace_info_md = gr.Markdown("")

    editor_rows = gr.State([])     # [(image_id, path), ...]
    editor_index = gr.State(0)

    # ---------------- Callbacks ----------------

    def current() -> Optional[Project]:
        return runner.current_project()

    def on_profile_change(name: str):
        p = profiles.get(name)
        if not p:
            return "Unknown profile."
        cap = p.get("caption", {}) or {}
        exp = p.get("export", {}) or {}
        return (
            f"**{p.get('display_name', name)}** — {p.get('description', '')}\n\n"
            f"- Style: {cap.get('style', '?')} · Language: "
            f"{cap.get('language', '?')} · Length: "
            f"{cap.get('length_default', '?')}\n"
            f"- Export target resolution: "
            f"{exp.get('target_side', '?')} px (0 = unchanged)\n"
            f"- Trainer hint: {exp.get('trainer_hints', '–')}\n"
            f"- Min resolution (suggested): "
            f"{p.get('min_resolution_side', '?')} px"
        )

    def on_trigger_change(trigger: str):
        warns = validate_trigger(trigger)
        if not warns:
            return "✅ Trigger word OK"
        return "⚠️ " + " · ".join(warns)

    def on_save(trigger, profile, length, position, extra, df, ds, forb):
        project = current()
        if project is None:
            raise gr.Error("No project loaded.")
        settings = _settings_from_ui(trigger, profile, length, position,
                                     extra, df, ds, forb)
        settings.save_to_project(project)
        return "✅ Saved."

    def on_preview(trigger, profile, length, position, extra, df, ds,
                   forb):
        project = current()
        if project is None:
            raise gr.Error("No project loaded.")
        warns = validate_trigger(trigger)
        if not trigger.strip():
            raise gr.Error("Please enter a trigger word.")
        settings = _settings_from_ui(trigger, profile, length, position,
                                     extra, df, ds, forb)
        results = preview_captions(project, cfg, settings, count=5)
        lines = ["**Preview (example images):**\n"]
        for path, caption, w in results:
            lines.append(f"- `{Path(path).name}`")
            lines.append(f"  > {caption or '_(empty)_'}")
            if w:
                lines.append(f"  ⚠️ {'; '.join(w)}")
        lines.append("\nStyle OK? Then start the batch. Adjust deviations "
                     "via length/profile/extra hints.")
        if warns:
            lines.append("\n**Trigger word notes:** "
                         + " · ".join(warns))
        return "\n\n".join(lines)

    def on_batch(trigger, profile, length, position, extra, df, ds,
                 forb, force):
        project = current()
        if project is None:
            raise gr.Error("No project loaded.")
        if not (trigger or "").strip():
            raise gr.Error("Please enter a trigger word.")
        settings = _settings_from_ui(trigger, profile, length, position,
                                     extra, df, ds, forb)
        settings.save_to_project(project)
        ok, msg = runner.start(
            "caption", _run_caption_batch_job,
            project=project, cfg=cfg, settings=settings, force=force,
        )
        return gr.update(active=ok), msg

    def on_cancel():
        return "Cancel requested …" if runner.cancel("caption") \
            else "No job running."

    def poll():
        project = current()
        active = runner.active("caption")
        return (runner.status_text("caption") if active
                else "No job running.",
                gr.update(active=active))

    # ---------------- Editor-Logik ----------------

    def _load_editor(project: Optional[Project], index: int):
        if project is None:
            return ("", "", "", "", [], 0, "No project loaded.")
        rows = [(r["id"], r["path"]) for r in kept_images(project)]
        if not rows:
            return ("", "", "", "", [], 0,
                    "No kept images to caption.")
        index = max(0, min(index, len(rows) - 1))
        image_id, path = rows[index]
        caps = project.get_captions()
        cap = caps.get(image_id)
        caption = cap["text"] if cap else ""
        warn = cap["warning"] if cap else "No caption yet — start the " \
                                          "batch or regenerate."
        edited = " · ✏️ manually edited" if cap and cap["manual_edit"] \
            else ""
        pos = f"Image {index + 1} / {len(rows)}{edited}"
        # Original nur ueber die Cache-Kopie anzeigen (Gradio-Sicherheit)
        disp = preview_path(project, {"id": image_id, "path": path})
        return (disp, caption, warn, rows, index, pos)

    def open_editor():
        return _load_editor(current(), 0)

    def nav_prev(rows: list, index: int):
        return _load_editor(current(), (index or 0) - 1)

    def nav_next(rows: list, index: int):
        return _load_editor(current(), (index or 0) + 1)

    def on_regen(image_path: str, rows: list, index: int,
                 trigger, profile, length, position, extra, df, ds,
                 forb):
        project = current()
        if project is None or not rows:
            raise gr.Error("No image to generate.")
        settings = _settings_from_ui(trigger, profile, length, position,
                                     extra, df, ds, forb)
        from core.captioning import build_caption_prompt, generate_caption, \
            postprocess_caption
        from core.vlm_client import make_client
        profiles_local = load_profiles()
        profile_data = profiles_local.get(settings.profile)
        if profile_data is None:
            raise gr.Error(f"Unknown profile: {settings.profile}")
        prompt = build_caption_prompt(
            project.mode, profile_data, settings,
            object_type=str(project.get_setting("object_type", "") or ""),
        )
        client = make_client(cfg)
        resp = generate_caption(client, image_path, prompt)
        if not resp.ok:
            raise gr.Error(f"VLM error: {resp.error}")
        caption, warns = postprocess_caption(resp.text, settings)
        image_id = rows[index][0]
        project.set_caption(image_id, caption, "; ".join(warns))
        project.conn.execute(
            "UPDATE captions SET manual_edit = 1 WHERE image_id = ?",
            (image_id,))
        project.commit()
        warn_md = ("⚠️ " + "; ".join(warns)) if warns else "✅ No warnings"
        return caption, warn_md

    def on_replace(search: str, replace: str, rows: list):
        project = current()
        if project is None or not rows:
            raise gr.Error("No captions available.")
        if not search:
            raise gr.Error("Search term missing.")
        n = 0
        with project._lock:  # noqa: SLF001 — bewusst für Batch-Update
            for image_id, _path in rows:
                row = project.conn.execute(
                    "SELECT text FROM captions WHERE image_id = ?",
                    (image_id,),
                ).fetchone()
                if row and search in row["text"]:
                    new_text = row["text"].replace(search, replace)
                    project.conn.execute(
                        "UPDATE captions SET text = ?, manual_edit = 1 "
                        "WHERE image_id = ?",
                        (new_text, image_id),
                    )
                    n += 1
            project.commit()
        # Editor neu laden (Caption des aktuellen Bildes kann sich geändert haben)
        path, caption, warn, rows2, index, pos = _load_editor(project, 0)
        return (f"✅ Updated {n} caption(s).", path, caption, warn,
                rows2, 0, pos)

    # ---------------- Verdrahtung ----------------
    settings_inputs = [trigger_box, profile_dd, length_radio,
                       position_radio, extra_box, describe_fixed_cb,
                       describe_style_cb, forbidden_box]
    profile_dd.change(on_profile_change, profile_dd, profile_info_md)
    trigger_box.change(on_trigger_change, trigger_box, trigger_warn_md)
    save_btn.click(on_save, settings_inputs, saved_md)
    preview_btn.click(on_preview, settings_inputs, preview_md)
    batch_btn.click(on_batch, [*settings_inputs, force_cb],
                    [timer, progress_md])
    cancel_btn.click(on_cancel, None, progress_md)
    timer.tick(poll, None, [progress_md, timer])

    # Editor öffnet sich beim ersten Betreten nicht automatisch (kein
    # Tab-Select-Hook hier); Button statt:
    open_btn = gr.Button(I18N("btn_open_editor"))
    open_btn.click(
        open_editor, None,
        [editor_img, editor_caption, editor_warn_md, editor_rows,
         editor_index, editor_pos_md],
    )
    prev_btn.click(nav_prev, [editor_rows, editor_index],
                   [editor_img, editor_caption, editor_warn_md,
                    editor_rows, editor_index, editor_pos_md])
    next_btn.click(nav_next, [editor_rows, editor_index],
                   [editor_img, editor_caption, editor_warn_md,
                    editor_rows, editor_index, editor_pos_md])

    def on_caption_save(caption: str, rows: list, index: int):
        project = current()
        if project is None or not rows:
            return gr.update()
        image_id = rows[index][0]
        project.set_caption(image_id, caption)
        project.conn.execute(
            "UPDATE captions SET manual_edit = 1 WHERE image_id = ?",
            (image_id,))
        project.commit()
        return "✅ Caption saved (marked as manually edited)."

    caption_save_btn = gr.Button(I18N("btn_save_caption"))
    caption_save_info = gr.Markdown("")
    caption_save_btn.click(
        on_caption_save, [editor_caption, editor_rows, editor_index],
        caption_save_info,
    )

    regen_btn.click(
        on_regen, [editor_img, editor_rows, editor_index, *settings_inputs],
        [editor_caption, editor_warn_md],
    )
    replace_all_btn.click(
        on_replace, [search_box, replace_box, editor_rows],
        [replace_info_md, editor_img, editor_caption, editor_warn_md,
         editor_rows, editor_index, editor_pos_md],
    )

    # ---------------- Export (Meilenstein 7) ----------------
    gr.Markdown(I18N("md_export_heading"))
    gr.Markdown(I18N("md_export_desc"))
    with gr.Row():
        export_dir_box = gr.Textbox(
            label=I18N("label_export_dir"),
        )
        # Scale/rename choice values are logic keys — not translated.
        scale_mode_dd = gr.Dropdown(
            choices=["unveraendert", "laengste_kante", "pixelzahl"],
            value="unveraendert", label=I18N("label_image_size"),
        )
        target_side_sl = gr.Slider(0, 4096, step=64, value=1024,
                                   label=I18N("label_target_side"))
        target_pixels_nb = gr.Number(value=1_000_000, precision=0,
                                     label=I18N("label_target_pixels"))
    with gr.Row():
        rename_radio = gr.Radio(choices=["original", "nummer"],
                                value="original",
                                label=I18N("label_filenames"))
        kohya_cb = gr.Checkbox(label=I18N("label_kohya"), value=False)
        repeats_sl = gr.Slider(1, 100, step=1, value=1,
                               label=I18N("label_repeats"))
        include_nocap_cb = gr.Checkbox(
            label=I18N("label_include_nocap"), value=False)
    profile_defaults_btn = gr.Button(I18N("btn_profile_defaults"))
    export_btn = gr.Button(I18N("btn_export_start"), variant="primary")
    export_cancel_btn = gr.Button(I18N("btn_export_cancel"))
    export_result_md = gr.Markdown("")
    export_timer = gr.Timer(value=2.0, active=False)

    def on_profile_defaults(profile_name: str):
        """Übernimmt Zielauflösung + Skalierungsmodus aus dem Profil."""
        p = profiles.get(profile_name)
        if not p:
            return gr.update(), gr.update()
        exp = p.get("export", {}) or {}
        side = int(exp.get("target_side", 1024) or 0)
        if side <= 0:
            return gr.update(value="unveraendert"), gr.update()
        return (gr.update(value="laengste_kante"),
                gr.update(value=side))

    def on_export(trigger, profile, length, position, extra, df, ds,
                  forb, export_dir, scale_mode, side, pixels, rename,
                  kohya, repeats, include_nocap):
        project = current()
        if project is None:
            raise gr.Error("No project loaded.")
        if not (trigger or "").strip():
            raise gr.Error("Please enter a trigger word (finish "
                           "captioning first).")
        settings = _settings_from_ui(trigger, profile, length, position,
                                     extra, df, ds, forb)
        opts = ExportOptions(
            target_dir=export_dir or "",
            scale_mode=scale_mode or "unveraendert",
            target_side=int(side or 1024),
            target_pixels=int(pixels or 1_000_000),
            rename_mode=rename or "original",
            kohya_folder=bool(kohya),
            kohya_repeats=int(repeats or 1),
            include_without_caption=bool(include_nocap),
        )
        ok, msg = runner.start(
            "export", _run_export_job,
            project=project, cfg=cfg, settings=settings, opts=opts,
        )
        return gr.update(active=ok), msg

    def on_export_cancel():
        return "Cancel requested …" if runner.cancel("export") \
            else "No export running."

    def poll_export():
        active = runner.active("export")
        return (runner.status_text("export") if active else "",
                gr.update(active=active))

    profile_defaults_btn.click(on_profile_defaults, profile_dd,
                               [scale_mode_dd, target_side_sl])
    export_btn.click(
        on_export,
        [*settings_inputs, export_dir_box, scale_mode_dd, target_side_sl,
         target_pixels_nb, rename_radio, kohya_cb, repeats_sl,
         include_nocap_cb],
        [export_timer, export_result_md],
    )
    export_cancel_btn.click(on_export_cancel, None, export_result_md)
    export_timer.tick(poll_export, None, [export_result_md, export_timer])

    return dict(
        timer=timer,
        progress_md=progress_md,
        on_profile_change=on_profile_change,
    )