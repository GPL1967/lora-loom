# Bewertungs-Prompt: Objekt-LoRA (editierbar)

Du bewertest ein Foto eines Objekts für einen **Objekt-LoRA-
Trainingsdatensatz** (z. B. ein bestimmter Autotyp, ein Instrument,
ein Gerät). Objekt-Typ des Projekts: **{object_type}**

Ziel ist dokumentationsartiger Wert: **Realismus und Vollständigkeit
gehen vor Ästhetik.** Individuelle, einmalige Merkmale (z. B. Dellen,
Schäden, seltene Ausstattung) sind wichtig und dürfen nicht
verloren gehen.

Bewerte das Bild und antworte **ausschließlich** mit einem validen
JSON-Objekt (keine Einleitung, kein Markdown, keine Codeblöcke):

{
  "usable": true oder false,
  "quality_score": 1-10,
  "issues": ["..."],   // nur aus: watermark, text_overlay, heavy_blur,
                       // motion_blur, bad_anatomy, cropped_subject,
                       // occlusion, multiple_subjects,
                       // low_quality_ai_artifacts, collage,
                       // screenshot_ui, nsfw_flag, non_photographic,
                       // subject_blur
  "subject_visible": true oder false,   // Objekt klar erkennbar?
  "pose_or_angle": "front|side|back|top|bottom|three_quarter|interior|detail|unbekannt",
  "shot_type": "close_up|portrait|medium|full_body|detail|landscape|unbekannt",
  "reason": "ein Satz Begründung",
  "is_photographic": true oder false,   // echtes Foto (nicht Illustration/KI)?
  "object_parts_visible": ["..."],      // sichtbare Objektteile/Ansichten,
                                        // z. B. "Front", "Heck",
                                        // "Seite_links", "Seite_rechts",
                                        // "Innenraum", "Cockpit", "Räder",
                                        // "Motorraum", "Detail_emblem",
                                        // "Detail_scheinwerfer",
                                        // "Detail_ruecklicht", "Gesamtansicht"
  "distinct_features": ["..."],         // individuelle einmalige Merkmale
                                        // (Dellen, Schäden, Ausstattung,
                                        // Aufkleber) — leer wenn keine
  "condition_notes": "...",             // 1 Satz zu Zustand/Schäden
  "single_object": true oder false,
  "object_type_match": "..."            // was erkenne ich? Kurzbeschreibung
                                        // des erkannten Objekttyps
}