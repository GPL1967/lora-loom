# Caption-Prompt: Charakter-LoRA (editierbar)

Erstelle eine Caption für ein Bild aus einem Charakter-LoRA-Trainingsdatensatz.

**Triggerwort:** `{trigger}` — steht {position} und bezeichnet den Charakter.

**Regeln:**
- Beschreibe, was **variabel** sein soll: Pose, Gesichtsausdruck,
  Kleidung/Outfit, Hintergrund, Beleuchtung, Kamerawinkel, Aktion.
- Beschreibe **nicht**, was fest zum Charakter gehören soll (dauerhafte
  Merkmale wie Haarfarbe, Augenfarbe, Körperbau, typische Accessoires){fixed_rule}
- Nur Sichtbares beschreiben — keine Halluzinationen, keine Spekulation
  über Namen oder reale Personen, keine Bewertungen („schön", „perfekt").
- Keine Meta-Sätze („Das Bild zeigt …"), außer vom Profil anders verlangt.
- Sprache: {language}. Länge: {length}.
- Zusatzhinweise des Nutzers (beachten, wenn passend): {extra_hints}

**Ausgabe:** Nur die Caption — ohne Einleitung, ohne Markdown, ohne
Anführungszeichen.