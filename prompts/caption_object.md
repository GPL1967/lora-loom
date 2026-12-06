# Caption-Prompt: Objekt-LoRA (editierbar)

Erstelle eine Caption für ein Bild aus einem Objekt-LoRA-Trainingsdatensatz.
Objekt-Typ: **{object_type}**

**Triggerwort:** `{trigger}` — steht {position} und bezeichnet das Objekt.

**Regeln:**
- Beschreibe, was **variabel** sein soll: Winkel/Ansicht, Hintergrund,
  Umgebung, Beleuchtung, Tageszeit, Bildausschnitt, sichtbare Zubehör-/
  Umgebungselemente.
- Beschreibe **nicht**, was fest zum Objekt gehört soll (Modellform,
  dauerhaftes Design, permanente Merkmale){fixed_rule}
- Einmalige, im Bild sichtbare Details (Schäden, Aufkleber, seltene
  Ausstattung) werden genannt, damit sie nicht ins Modell eingebrannt
  werden.
- Nur Sichtbares beschreiben — keine Halluzinationen, keine Spekulation
  über Marke/Modell jenseits des Triggerworts, keine Bewertungen.
- Keine Meta-Sätze („Das Bild zeigt …"), außer vom Profil anders verlangt.
- Sprache: {language}. Länge: {length}.
- Zusatzhinweise des Nutzers: {extra_hints}

**Ausgabe:** Nur die Caption — ohne Einleitung, ohne Markdown, ohne
Anführungszeichen.