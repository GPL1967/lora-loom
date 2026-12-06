"""Bilingual UI strings (English default, German optional).

Single ``gr.I18n`` instance used by all tabs. English is the default
language; Gradio resolves the language from the browser locale and its
built-in language selector when the app is launched with ``i18n=I18N``.

Only BUILD-TIME display strings belong here (labels, info texts,
placeholders, button values, markdown texts, headings). Values used by
application logic (radio choices, status codes, sort keys, profile
names, provider presets) are deliberately NOT translated.

Runtime callback strings (gr.Error texts, status messages returned from
functions) are plain English in the source files and are not part of
this dictionary.
"""

from __future__ import annotations

import gradio as gr

I18N = gr.I18n(
    en={
        # ---- app.py ----
        "app_header": (
            "# 🧵 LoRA Loom\n"
            "Weave a clean, tagged LoRA training dataset from a large, "
            "unsorted pool of images. **Everything runs locally and "
            "offline.**"
        ),
        "vlm_status_initial": "VLM status: *not checked yet*",
        "btn_check_vlm": "Check VLM server",
        "tab_import": "1 · Import",
        "tab_presort": "2 · Pre-sorting",
        "tab_review": "3 · Review",
        "tab_caption": "4 · Captioning & Export",
        "md_presort_intro": (
            "## Technical pre-sorting\n"
            "1. **Measure features** (sharpness, exposure, contrast, "
            "pHash; already-measured images are skipped)\n"
            "2. **Apply rules** (status assignment; repeatable at any "
            "time, even after slider changes — without recomputation)"
        ),
        "md_review_intro": (
            "## Review\n"
            "Clicking an image opens the detail view (metrics, VLM "
            "reasoning, 100% crop). Batch actions apply to the "
            "currently filtered list. Manual decisions always take "
            "precedence."
        ),
        "md_caption_intro": (
            "## Captioning\n"
            "Set the trigger word, choose a profile, **preview first** "
            "on example images, then run the batch over all kept "
            "images. Afterwards review in the editor and use "
            "search/replace if needed."
        ),
        # ---- import_tab.py ----
        "label_load_project": "Load existing project",
        "info_load_project": "or enter a new name below",
        "label_new_project": "New project (name)",
        "placeholder_new_project": "e.g. patient_x_char",
        "label_mode": "Mode",
        "info_mode": (
            "Character = person/individual · Style = visual language · "
            "Object = item (e.g. a specific car model)"
        ),
        "label_object_type": "Object type (object mode only)",
        "placeholder_object_type": 'e.g. "BMW E36" or "caliper"',
        "info_object_type": "Used in rating and caption prompts",
        "label_preset": "Quality preset",
        "info_preset": "medical_strict: realism over aesthetics, stricter thresholds",
        "label_ref_images": "Reference images (character only, optional, 1–3)",
        "placeholder_ref_images": "Paths, comma-separated",
        "label_folder": "Images folder (recursive)",
        "label_optional_formats": "Include optional formats (avif/jxl)",
        "btn_import_start": "Start import",
        "btn_import_cancel": "Cancel import",
        "md_no_job": "No job running.",
        "label_gallery_images": "Images (thumbnails)",
        "md_no_project": "No project loaded.",
        "btn_prev": "◀ Back",
        "btn_next": "Next ▶",
        "label_page_size": "Images per page",
        # ---- presort_tab.py ----
        "acc_vlm_connection": (
            "VLM connection: choose provider, endpoint and model"
        ),
        "label_provider": "Provider (only sets the address — model freely choosable)",
        "label_endpoint": "Endpoint (OpenAI-compatible, always LOCAL)",
        "label_apikey": "API key (usually irrelevant locally)",
        "label_model": "Model",
        "info_model": (
            "Use 'Load models from server' to fill the list — "
            "or type the name manually"
        ),
        "btn_load_models": "Load models from server",
        "btn_save_vlm": "Save VLM settings",
        "acc_thresholds": "Thresholds (adjustable, no recomputation)",
        "label_min_side": "Min resolution (shortest edge, px)",
        "label_sharpness": "Sharpness threshold (Laplace variance)",
        "label_exp_min": "Exposure min (mean brightness)",
        "label_exp_max": "Exposure max (mean brightness)",
        "label_contrast": "Contrast min (standard deviation)",
        "label_hamming": "pHash distance for near-duplicates",
        "btn_save_thresholds": "Save thresholds",
        "btn_measure": "1) Measure features (cache-aware)",
        "btn_decide": "2) Apply rules (no recomputation)",
        "btn_cancel": "Cancel",
        "btn_cluster": "3) Group similar/redundant images (embeddings)",
        "label_keep_per_cluster": "Images to keep per cluster (diversity)",
        "md_no_clusters": "No clusters yet.",
        "btn_rating": "4) VLM rating",
        "label_mock_vlm": "Use mock VLM (testable without a server)",
        "btn_refresh": "Refresh overview",
        # ---- review_tab.py ----
        "sort_import": "Order (import)",
        "sort_filename": "Filename",
        "sort_sharpness_desc": "Sharpness (best first)",
        "sort_sharpness_asc": "Sharpness (worst first)",
        "sort_score": "VLM score (best first)",
        "sort_resolution": "Resolution (largest first)",
        "sort_cluster": "Cluster",
        "label_status_filter": "Status filter (empty = all)",
        "label_reason_filter": "Reason filter",
        "label_search": "Search (filename/path)",
        "label_sort": "Sort order",
        "label_cluster": "Cluster",
        "btn_refresh_list": "Refresh list / apply filters",
        "label_gallery_review": (
            "Images — clicking opens the detail view. Batch actions "
            "apply to the currently displayed (filtered) list."
        ),
        "md_no_data": "No data yet.",
        "label_detail": "Detail view (original)",
        "label_crop": "100% crop (sharpness check)",
        "md_click_image": "Click an image …",
        "btn_keep": "✓ Keep",
        "btn_reject": "✗ Reject",
        "btn_auto": "Reset to auto",
        "btn_representative": "Set as cluster representative",
        "btn_batch_keep": "Keep all shown",
        "btn_batch_reject": "Reject all shown",
        "btn_confirm_rejects": "Confirm all auto_reject",
        "btn_reject_dups": "Reject all duplicates",
        "btn_confirm_selection": "Confirm selection → continue to captioning",
        # ---- caption_tab.py ----
        "label_trigger": "Trigger word",
        "placeholder_trigger": "e.g. ohwx_char or sks_style",
        "info_trigger": "No spaces; use a distinctive token if possible",
        "label_profile": "Target model profile",
        "info_profile": (
            "Determines caption style, length and export settings "
            "(YAML in profiles/, changeable without code changes)"
        ),
        "label_caption_length": "Caption length",
        "label_trigger_position": "Trigger word position",
        "label_extra": "Extra hints (free text)",
        "placeholder_extra": 'e.g. "always mention clothing"',
        "label_describe_fixed": (
            "Describe fixed features (character mode)"
        ),
        "label_describe_style": "Style words allowed (style mode)",
        "label_forbidden": "Forbidden list (comma-separated)",
        "placeholder_forbidden": "e.g. beautiful, perfect",
        "btn_save_caption_settings": "Save caption settings",
        "btn_preview": "Preview on 3–5 example images",
        "btn_batch": "Batch: caption all kept images",
        "label_force": "Overwrite existing captions (force)",
        "md_editor_heading": "### Caption editor",
        "label_image": "Image",
        "label_caption": "Caption (editable)",
        "btn_previous": "◀ Previous",
        "btn_next_caption": "Next ▶",
        "btn_regen": "Regenerate",
        "label_search_captions": "Search (in all captions)",
        "label_replace_with": "Replace with",
        "btn_replace_apply": "Apply search/replace",
        "btn_open_editor": "Open editor (first kept image)",
        "btn_save_caption": "Save caption",
        "md_export_heading": "---\n### Export",
        "md_export_desc": (
            "Creates `image.ext` + `image.txt` pairs plus "
            "`dataset_manifest.json`. **The original images remain "
            "unchanged.**"
        ),
        "label_export_dir": "Target folder (empty = project/export/dataset_<time>)",
        "label_image_size": "Image size",
        "label_target_side": "Target resolution (longest edge, px)",
        "label_target_pixels": "Target pixel count",
        "label_filenames": "Filenames",
        "label_kohya": "Kohya structure <repeats>_<triggerword>/",
        "label_repeats": "Repeats",
        "label_include_nocap": "Export images without caption anyway",
        "btn_profile_defaults": "Apply profile defaults (target resolution from profile)",
        "btn_export_start": "Start export",
        "btn_export_cancel": "Cancel export",
    },
    de={
        # ---- app.py ----
        "app_header": (
            "# 🧵 LoRA Loom\n"
            "Webe aus einem großen, unsortierten Bilderpool einen "
            "sauberen, getaggten LoRA-Trainingsdatensatz. **Alles läuft "
            "lokal und offline.**"
        ),
        "vlm_status_initial": "VLM-Status: *noch nicht geprüft*",
        "btn_check_vlm": "VLM-Server prüfen",
        "tab_import": "1 · Import",
        "tab_presort": "2 · Vorsortierung",
        "tab_review": "3 · Sichtung",
        "tab_caption": "4 · Captioning & Export",
        "md_presort_intro": (
            "## Technische Vorsortierung\n"
            "1. **Merkmale messen** (Schärfe, Belichtung, Kontrast, "
            "pHash; bereits Gemessene werden übersprungen)\n"
            "2. **Regeln anwenden** (Statusvergabe; jederzeit "
            "wiederholbar, auch nach Slider-Änderung — ohne "
            "Neuberechnung)"
        ),
        "md_review_intro": (
            "## Sichtung\n"
            "Bilder anklicken öffnet die Detailansicht "
            "(Metriken, VLM-Begründung, 100%-Ausschnitt). "
            "Batch-Aktionen wirken auf die aktuell gefilterte "
            "Liste. Manuelle Entscheidungen haben immer Vorrang."
        ),
        "md_caption_intro": (
            "## Captioning\n"
            "Triggerwort setzen, Profil wählen, **zuerst Vorschau** "
            "an Beispielbildern prüfen, dann Batch über alle "
            "behaltenen Bilder. Danach im Editor kontrollieren "
            "und bei Bedarf Suchen/Ersetzen."
        ),
        # ---- import_tab.py ----
        "label_load_project": "Bestehendes Projekt laden",
        "info_load_project": "oder unten einen neuen Namen eingeben",
        "label_new_project": "Neues Projekt (Name)",
        "placeholder_new_project": "z. B. patient_x_char",
        "label_mode": "Modus",
        "info_mode": (
            "Charakter = Person/Individuum · Stil = Bildsprache · "
            "Objekt = Gegenstand (z. B. ein bestimmter Autotyp)"
        ),
        "label_object_type": "Objekt-Typ (nur Objekt-Modus)",
        "placeholder_object_type": 'z. B. "BMW E36" oder "Messschieber"',
        "info_object_type": "Wird in die Bewertungs- und Caption-Prompts eingesetzt",
        "label_preset": "Qualitäts-Preset",
        "info_preset": "medical_strict: Realismus vor Ästhetik, strengere Schwellwerte",
        "label_ref_images": "Referenzbilder (nur Charakter, optional, 1–3)",
        "placeholder_ref_images": "Pfade, mit Komma getrennt",
        "label_folder": "Bilderordner (rekursiv)",
        "label_optional_formats": "Optionale Formate (avif/jxl) einbeziehen",
        "btn_import_start": "Import starten",
        "btn_import_cancel": "Import abbrechen",
        "md_no_job": "Kein Job aktiv.",
        "label_gallery_images": "Bilder (Thumbnails)",
        "md_no_project": "Kein Projekt geladen.",
        "btn_prev": "◀ Zurück",
        "btn_next": "Weiter ▶",
        "label_page_size": "Bilder pro Seite",
        # ---- presort_tab.py ----
        "acc_vlm_connection": (
            "VLM-Verbindung: Provider, Endpoint und Modell wählen"
        ),
        "label_provider": "Provider (setzt nur die Adresse — Modell frei wählbar)",
        "label_endpoint": "Endpoint (OpenAI-kompatibel, immer LOKAL)",
        "label_apikey": "API-Key (lokal meist egal)",
        "label_model": "Modell",
        "info_model": (
            "Mit 'Modelle vom Server laden' die Liste fuellen - "
            "oder Namen manuell eintippen"
        ),
        "btn_load_models": "Modelle vom Server laden",
        "btn_save_vlm": "VLM-Einstellungen speichern",
        "acc_thresholds": "Schwellwerte (anpassbar, ohne Neuberechnung)",
        "label_min_side": "Mindestauflösung (kürzeste Kante, px)",
        "label_sharpness": "Schärfe-Schwelle (Laplace-Varianz)",
        "label_exp_min": "Belichtung min (Ø-Helligkeit)",
        "label_exp_max": "Belichtung max (Ø-Helligkeit)",
        "label_contrast": "Kontrast min (Standardabweichung)",
        "label_hamming": "pHash-Distanz für Beinahe-Duplikate",
        "btn_save_thresholds": "Schwellwerte speichern",
        "btn_measure": "1) Merkmale messen (Cache-aware)",
        "btn_decide": "2) Regeln anwenden (ohne Neuberechnung)",
        "btn_cancel": "Abbrechen",
        "btn_cluster": "3) Ähnliche/Redundante gruppieren (Embeddings)",
        "label_keep_per_cluster": "Bilder pro Cluster behalten (Diversität)",
        "md_no_clusters": "Noch keine Cluster.",
        "btn_rating": "4) VLM-Bewertung",
        "label_mock_vlm": "Mock-VLM verwenden (ohne Server testbar)",
        "btn_refresh": "Übersicht aktualisieren",
        # ---- review_tab.py ----
        "sort_import": "Reihenfolge (Import)",
        "sort_filename": "Dateiname",
        "sort_sharpness_desc": "Schärfe (beste zuerst)",
        "sort_sharpness_asc": "Schärfe (schlechteste zuerst)",
        "sort_score": "VLM-Score (beste zuerst)",
        "sort_resolution": "Auflösung (grösste zuerst)",
        "sort_cluster": "Cluster",
        "label_status_filter": "Status-Filter (leer = alle)",
        "label_reason_filter": "Grund-Filter",
        "label_search": "Suche (Dateiname/Pfad)",
        "label_sort": "Sortierung",
        "label_cluster": "Cluster",
        "btn_refresh_list": "Liste aktualisieren / Filter anwenden",
        "label_gallery_review": (
            "Bilder — Klick öffnet die Detailansicht. Batch-Aktionen "
            "wirken auf die aktuell angezeigte (gefilterte) Liste."
        ),
        "md_no_data": "Noch keine Daten.",
        "label_detail": "Detailansicht (Original)",
        "label_crop": "100%-Ausschnitt (Schärfe-Check)",
        "md_click_image": "Bild anklicken …",
        "btn_keep": "✓ Behalten",
        "btn_reject": "✗ Verwerfen",
        "btn_auto": "Zurück auf auto",
        "btn_representative": "Als Cluster-Vertreter machen",
        "btn_batch_keep": "Alle Angezeigten behalten",
        "btn_batch_reject": "Alle Angezeigten verwerfen",
        "btn_confirm_rejects": "Alle auto_reject bestätigen",
        "btn_reject_dups": "Alle Duplikate verwerfen",
        "btn_confirm_selection": "Auswahl bestätigen → weiter zu Captioning",
        # ---- caption_tab.py ----
        "label_trigger": "Triggerwort",
        "placeholder_trigger": "z. B. ohwx_char oder sks_style",
        "info_trigger": "Keine Leerzeichen, möglichst eindeutiges Token",
        "label_profile": "Zielmodell-Profil",
        "info_profile": (
            "Bestimmt Caption-Stil, Länge und Export-Vorgaben "
            "(YAML in profiles/, ohne Code änderbar)"
        ),
        "label_caption_length": "Caption-Länge",
        "label_trigger_position": "Position des Triggerworts",
        "label_extra": "Zusatzhinweise (Freitext)",
        "placeholder_extra": 'z. B. "Kleidung immer nennen"',
        "label_describe_fixed": "Feste Merkmale mit beschreiben (Charakter-Modus)",
        "label_describe_style": "Stilwörter erlaubt (Stil-Modus)",
        "label_forbidden": "Verbotsliste (Komma-getrennt)",
        "placeholder_forbidden": "z. B. beautiful, perfect",
        "btn_save_caption_settings": "Caption-Einstellungen speichern",
        "btn_preview": "Vorschau an 3–5 Beispielbildern",
        "btn_batch": "Batch: alle behaltenen Bilder captionen",
        "label_force": "Bestehende Captions überschreiben (force)",
        "md_editor_heading": "### Caption-Editor",
        "label_image": "Bild",
        "label_caption": "Caption (editierbar)",
        "btn_previous": "◀ Vorheriges",
        "btn_next_caption": "Nächstes ▶",
        "btn_regen": "Neu generieren",
        "label_search_captions": "Suchen (in allen Captions)",
        "label_replace_with": "Ersetzen mit",
        "btn_replace_apply": "Suchen/Ersetzen anwenden",
        "btn_open_editor": "Editor öffnen (erstes behaltenes Bild)",
        "btn_save_caption": "Caption speichern",
        "md_export_heading": "---\n### Export",
        "md_export_desc": (
            "Erzeugt `bild.ext` + `bild.txt`-Paare sowie "
            "`dataset_manifest.json`. **Die Originalbilder bleiben "
            "unverändert.**"
        ),
        "label_export_dir": "Zielordner (leer = projekt/export/dataset_<Zeit>)",
        "label_image_size": "Bildgröße",
        "label_target_side": "Zielauflösung (längste Kante, px)",
        "label_target_pixels": "Ziel-Pixelzahl",
        "label_filenames": "Dateinamen",
        "label_kohya": "Kohya-Struktur <repeats>_<triggerwort>/",
        "label_repeats": "Repeats",
        "label_include_nocap": "Bilder ohne Caption trotzdem exportieren",
        "btn_profile_defaults": "Profil-Defaults übernehmen (Zielauflösung aus Profil)",
        "btn_export_start": "Export starten",
        "btn_export_cancel": "Export abbrechen",
    },
)