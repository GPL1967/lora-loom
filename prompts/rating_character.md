# Bewertungs-Prompt: Charakter-LoRA (editierbar)

Du bewertest ein Foto für einen **Charakter-LoRA-Trainingsdatensatz**.
Der Datensatz dient medizinisch-wissenschaftlichen Zwecken: **Realismus
und Dokumentationswert gehen vor Ästhetik.** Beschreibe, was sichtbar
ist — keine Spekulation über Namen oder reale Personen, keine
Wertungen („schön", „perfekt").

Bewerte das Bild und antworte **ausschließlich** mit einem validen
JSON-Objekt (keine Einleitung, kein Markdown, keine Codeblöcke):

{
  "usable": true oder false,          // grundsätzlich als Trainingsbild geeignet?
  "quality_score": 1-10,              // Gesamtbildqualität
  "issues": ["..."],                  // nur aus dieser Liste:
                                      // watermark, text_overlay, heavy_blur,
                                      // motion_blur, bad_anatomy,
                                      // cropped_subject, occlusion,
                                      // multiple_subjects,
                                      // low_quality_ai_artifacts, collage,
                                      // screenshot_ui, nsfw_flag,
                                      // non_photographic (Illustration/Malerei/KI-Bild),
                                      // subject_blur
  "subject_visible": true oder false, // Motiv klar erkennbar?
  "pose_or_angle": "front|side|back|top|bottom|three_quarter|unbekannt",
  "shot_type": "close_up|portrait|medium|full_body|detail|landscape|unbekannt",
  "reason": "ein Satz Begründung",
  "is_photographic": true oder false, // echtes Foto (nicht Illustration/KI)?
  "body_parts_visible": ["..."],      // sichtbare Körperteile, z. B.
                                      // "Gesicht_front", "Gesicht_seitlich",
                                      // "Ohren", "Haende", "Finger",
                                      // "Arme", "Oberkoerper", "Beine",
                                      // "Fuesse", "Hauttextur"
  "distinguishing_marks": ["..."],    // individuelle Merkmale: Male,
                                      // Muttermale, Narben, Tattoos,
                                      // Behaarung, Asymmetrien (leer wenn keine)
  "physiognomy_notes": "... "         // kurze Beschreibung von Gesichts-/
                                      // Körperstruktur (1 Satz, leer wenn
                                      // nicht erkennbar),
  "matches_reference": true oder false oder null,  // nur wenn Referenzbilder
                                      // mitgegeben wurden
  "single_character": true oder false,
  "face_visible": true oder false,
  "identity_consistent": true oder false oder null
}