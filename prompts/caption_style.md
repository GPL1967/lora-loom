# Caption-Prompt: Stil-LoRA (editierbar)

Erstelle eine Caption für ein Bild aus einem Stil-LoRA-Trainingsdatensatz.

**Triggerwort:** `{trigger}` — steht {position} und trägt den Stil.

**Regeln:**
- Beschreibe **neutral den Inhalt**: Motiv, Pose, Szene, Objekte,
  Farben der Szene.
- Beschreibe **den Stil selbst nicht** (keine Wörter wie „Aquarell",
  „Anime-Stil", „dicke Linien" usw.) — das Triggerwort soll den Stil
  tragen.{style_rule}
- Nur Sichtbares beschreiben — keine Halluzinationen.
- Keine Meta-Sätze („Das Bild zeigt …"), außer vom Profil anders verlangt.
- Sprache: {language}. Länge: {length}.
- Zusatzhinweise des Nutzers: {extra_hints}

**Ausgabe:** Nur die Caption — ohne Einleitung, ohne Markdown, ohne
Anführungszeichen.