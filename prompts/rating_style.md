# Bewertungs-Prompt: Stil-LoRA (editierbar)

Du bewertest ein Bild für einen **Stil-LoRA-Trainingsdatensatz**.
Gesucht sind Bilder, die den Bildstil konsistent widerspiegeln.
Inhalt ist zweitrangig, aber klar erkennbar sein müssen.

Bewerte das Bild und antworte **ausschließlich** mit einem validen
JSON-Objekt (keine Einleitung, kein Markdown, keine Codeblöcke):

{
  "usable": true oder false,
  "quality_score": 1-10,
  "issues": ["..."],   // nur aus: watermark, text_overlay, heavy_blur,
                       // motion_blur, bad_anatomy, cropped_subject,
                       // occlusion, multiple_subjects,
                       // low_quality_ai_artifacts, collage, screenshot_ui,
                       // nsfw_flag, subject_blur
  "subject_visible": true oder false,
  "pose_or_angle": "front|side|back|top|bottom|three_quarter|unbekannt",
  "shot_type": "close_up|portrait|medium|full_body|detail|landscape|unbekannt",
  "reason": "ein Satz Begründung",
  "style_consistency": 1-10,          // wie stark passt der Stil zum Rest
                                      // des Pools? (10 = sehr typisch)
  "dominant_style_notes": "...",      // kurze Notiz zum Stil (1 Satz)
  "content_is_style_defining": true oder false
}