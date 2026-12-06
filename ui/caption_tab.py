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
                label="Triggerwort",
                placeholder="z. B. ohwx_char oder sks_style",
                info="Keine Leerzeichen, möglichst eindeutiges Token",
            )
            trigger_warn_md = gr.Markdown("")
            profile_dd = gr.Dropdown(
                choices=sorted(profiles.keys()),
                value="krea2",
                label="Zielmodell-Profil",
                info="Bestimmt Caption-Stil, Länge und Export-Vorgaben "
                     "(YAML in profiles/, ohne Code änderbar)",
            )
            profile_info_md = gr.Markdown("")
        with gr.Column():
            length_radio = gr.Radio(
                choices=["kurz", "mittel", "lang"], value="mittel",
                label="Caption-Länge",
            )
            position_radio = gr.Radio(
                choices=["anfang", "ende"], value="anfang",
                label="Position des Triggerworts",
            )
            extra_box = gr.Textbox(
                label="Zusatzhinweise (Freitext)",
                placeholder='z. B. "Kleidung immer nennen"',
            )
            describe_fixed_cb = gr.Checkbox(
                label="Feste Merkmale mit beschreiben (Charakter-Modus)",
                value=False,
            )
            describe_style_cb = gr.Checkbox(
                label="Stilwörter erlaubt (Stil-Modus)", value=False,
            )
            forbidden_box = gr.Textbox(
                label="Verbotsliste (Komma-getrennt)",
                placeholder="z. B. beautiful, perfect",
            )
            save_btn = gr.Button("Caption-Einstellungen speichern")
            saved_md = gr.Markdown("")

    with gr.Row():
        preview_btn = gr.Button("Vorschau an 3–5 Beispielbildern")
        batch_btn = gr.Button("Batch: alle behaltenen Bilder captionen",
                              variant="primary")
        force_cb = gr.Checkbox(label="Bestehende Captions überschreiben "
                                       "(force)", value=False)
        cancel_btn = gr.Button("Abbrechen")
    progress_md = gr.Markdown("Kein Job aktiv.")
    timer = gr.Timer(value=2.0, active=False)
    preview_md = gr.Markdown("")

    # ---------------- Editor ----------------
    gr.Markdown("### Caption-Editor")
    with gr.Row():
        editor_img = gr.Image(label="Bild", type="filepath", height=320)
        with gr.Column():
            editor_caption = gr.Textbox(
                label="Caption (editierbar)", lines=6,
            )
            editor_warn_md = gr.Markdown("")
            with gr.Row():
                prev_btn = gr.Button("◀ Vorheriges")
                next_btn = gr.Button("Nächstes ▶")
                regen_btn = gr.Button("Neu generieren")
            editor_pos_md = gr.Markdown("")
    with gr.Row():
        search_box = gr.Textbox(label="Suchen (in allen Captions)")
        replace_box = gr.Textbox(label="Ersetzen mit")
        replace_all_btn = gr.Button("Suchen/Ersetzen anwenden")
        replace_info_md = gr.Markdown("")

    editor_rows = gr.State([])     # [(image_id, path), ...]
    editor_index = gr.State(0)

    # ---------------- Callbacks ----------------

    def current() -> Optional[Project]:
        return runner.current_project()

    def on_profile_change(name: str):
        p = profiles.get(name)
        if not p:
            return "Unbekanntes Profil."
        cap = p.get("caption", {}) or {}
        exp = p.get("export", {}) or {}
        return (
            f"**{p.get('display_name', name)}** — {p.get('description', '')}\n\n"
            f"- Stil: {cap.get('style', '?')} · Sprache: "
            f"{cap.get('language', '?')} · Länge: "
            f"{cap.get('length_default', '?')}\n"
            f"- Export-Zielauflösung: "
            f"{exp.get('target_side', '?')} px (0 = unverändert)\n"
            f"- Trainer-Hinweis: {exp.get('trainer_hints', '–')}\n"
            f"- Mindestauflösung (Vorschlag): "
            f"{p.get('min_resolution_side', '?')} px"
        )

    def on_trigger_change(trigger: str):
        warns = validate_trigger(trigger)
        if not warns:
            return "✅ Triggerwort-okay"
        return "⚠️ " + " · ".join(warns)

    def on_save(trigger, profile, length, position, extra, df, ds, forb):
        project = current()
        if project is None:
            raise gr.Error("Kein Projekt geladen.")
        settings = _settings_from_ui(trigger, profile, length, position,
                                     extra, df, ds, forb)
        settings.save_to_project(project)
        return "✅ Gespeichert."

    def on_preview(trigger, profile, length, position, extra, df, ds,
                   forb):
        project = current()
        if project is None:
            raise gr.Error("Kein Projekt geladen.")
        warns = validate_trigger(trigger)
        if not trigger.strip():
            raise gr.Error("Bitte Triggerwort eingeben.")
        settings = _settings_from_ui(trigger, profile, length, position,
                                     extra, df, ds, forb)
        results = preview_captions(project, cfg, settings, count=5)
        lines = ["**Vorschau (Beispielbilder):**\n"]
        for path, caption, w in results:
            lines.append(f"- `{Path(path).name}`")
            lines.append(f"  > {caption or '_(leer)_'}")
            if w:
                lines.append(f"  ⚠️ {'; '.join(w)}")
        lines.append("\nPasst der Stil? Dann Batch starten. Abweichungen "
                     "über Länge/Profil/Zusatzhinweise anpassen.")
        if warns:
            lines.append("\n**Hinweise zum Triggerwort:** "
                         + " · ".join(warns))
        return "\n\n".join(lines)

    def on_batch(trigger, profile, length, position, extra, df, ds,
                 forb, force):
        project = current()
        if project is None:
            raise gr.Error("Kein Projekt geladen.")
        if not (trigger or "").strip():
            raise gr.Error("Bitte Triggerwort eingeben.")
        settings = _settings_from_ui(trigger, profile, length, position,
                                     extra, df, ds, forb)
        settings.save_to_project(project)
        ok, msg = runner.start(
            "caption", _run_caption_batch_job,
            project=project, cfg=cfg, settings=settings, force=force,
        )
        return gr.update(active=ok), msg

    def on_cancel():
        return "Abbruch angefordert …" if runner.cancel("caption") \
            else "Kein Job aktiv."

    def poll():
        project = current()
        active = runner.active("caption")
        return (runner.status_text("caption") if active
                else "Kein Job aktiv.",
                gr.update(active=active))

    # ---------------- Editor-Logik ----------------

    def _load_editor(project: Optional[Project], index: int):
        if project is None:
            return ("", "", "", "", [], 0, "Kein Projekt geladen.")
        rows = [(r["id"], r["path"]) for r in kept_images(project)]
        if not rows:
            return ("", "", "", "", [], 0,
                    "Keine behaltenen Bilder zum Captionen.")
        index = max(0, min(index, len(rows) - 1))
        image_id, path = rows[index]
        caps = project.get_captions()
        cap = caps.get(image_id)
        caption = cap["text"] if cap else ""
        warn = cap["warning"] if cap else "Noch keine Caption — Batch " \
                                          "starten oder neu generieren."
        edited = " · ✏️ manuell editiert" if cap and cap["manual_edit"] \
            else ""
        pos = f"Bild {index + 1} / {len(rows)}{edited}"
        return (path, caption, warn, rows, index, pos)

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
            raise gr.Error("Kein Bild zum Generieren.")
        settings = _settings_from_ui(trigger, profile, length, position,
                                     extra, df, ds, forb)
        from core.captioning import build_caption_prompt, generate_caption, \
            postprocess_caption
        from core.vlm_client import make_client
        profiles_local = load_profiles()
        profile_data = profiles_local.get(settings.profile)
        if profile_data is None:
            raise gr.Error(f"Unbekanntes Profil: {settings.profile}")
        prompt = build_caption_prompt(
            project.mode, profile_data, settings,
            object_type=str(project.get_setting("object_type", "") or ""),
        )
        client = make_client(cfg)
        resp = generate_caption(client, image_path, prompt)
        if not resp.ok:
            raise gr.Error(f"VLM-Fehler: {resp.error}")
        caption, warns = postprocess_caption(resp.text, settings)
        image_id = rows[index][0]
        project.set_caption(image_id, caption, "; ".join(warns))
        project.conn.execute(
            "UPDATE captions SET manual_edit = 1 WHERE image_id = ?",
            (image_id,))
        project.commit()
        warn_md = ("⚠️ " + "; ".join(warns)) if warns else "✅ Ohne Warnungen"
        return caption, warn_md

    def on_replace(search: str, replace: str, rows: list):
        project = current()
        if project is None or not rows:
            raise gr.Error("Keine Captions vorhanden.")
        if not search:
            raise gr.Error("Suchbegriff fehlt.")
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
        return (f"✅ {n} Caption(s) aktualisiert.", path, caption, warn,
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
    open_btn = gr.Button("Editor öffnen (erstes behaltenes Bild)")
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
        return "✅ Caption gespeichert (als manuell editiert markiert)."

    caption_save_btn = gr.Button("Caption speichern")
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
    gr.Markdown("---\n### Export")
    gr.Markdown(
        "Erzeugt `bild.ext` + `bild.txt`-Paare sowie "
        "`dataset_manifest.json`. **Die Originalbilder bleiben "
        "unverändert.**"
    )
    with gr.Row():
        export_dir_box = gr.Textbox(
            label="Zielordner (leer = projekt/export/dataset_<Zeit>)",
        )
        scale_mode_dd = gr.Dropdown(
            choices=["unveraendert", "laengste_kante", "pixelzahl"],
            value="unveraendert", label="Bildgröße",
        )
        target_side_sl = gr.Slider(0, 4096, step=64, value=1024,
                                   label="Zielauflösung (längste Kante, px)")
        target_pixels_nb = gr.Number(value=1_000_000, precision=0,
                                     label="Ziel-Pixelzahl")
    with gr.Row():
        rename_radio = gr.Radio(choices=["original", "nummer"],
                                value="original", label="Dateinamen")
        kohya_cb = gr.Checkbox(label="Kohya-Struktur "
                                    "<repeats>_<triggerwort>/", value=False)
        repeats_sl = gr.Slider(1, 100, step=1, value=1,
                               label="Repeats")
        include_nocap_cb = gr.Checkbox(
            label="Bilder ohne Caption trotzdem exportieren", value=False)
    profile_defaults_btn = gr.Button(
        "Profil-Defaults übernehmen (Zielauflösung aus Profil)")
    export_btn = gr.Button("Export starten", variant="primary")
    export_cancel_btn = gr.Button("Export abbrechen")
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
            raise gr.Error("Kein Projekt geladen.")
        if not (trigger or "").strip():
            raise gr.Error("Bitte Triggerwort eingeben (Captioning "
                           "erst abschließen).")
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
        return "Abbruch angefordert …" if runner.cancel("export") \
            else "Kein Export aktiv."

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