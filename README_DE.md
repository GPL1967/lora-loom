# 🧵 LoRA Loom (Deutsch)

[English version](README.md) · [MIT License](LICENSE)

Erstellt aus einem großen, unsortierten Bilderpool einen sauberen,
getaggten **LoRA-Trainingsdatensatz** — für **Charakter-LoRAs**
(Personen), **Stil-LoRAs** (Bildsprache) und **Objekt-LoRAs**
(Gegenstände, z. B. ein bestimmter Autotyp) — vollständig **offline
und lokal**. Einzige erlaubte Netzwerkverbindung ist der selbst
konfigurierte lokale Vision-LLM-Endpoint.

**VLM frei wählbar:** In Tab 2 („VLM-Verbindung") stellst du Provider
(LM Studio, llama.cpp, vLLM, … bzw. eigene Adresse), Endpoint und
Modell ein. Mit „Modelle vom Server laden" listet die App die auf dem
Server verfügbaren Vision-Modelle auf — kein fest vorgegebenes Modell.

## Wofür es gibt

Datensätze von Hand zu kuratieren kostet Hunderte Stunden: Duplikate
finden, unscharfe Bilder aussortieren, prüfen ob Winkel und
Körperteile (oder Objektansichten) abgedeckt sind, Captions schreiben.
LoRA Loom erledigt die maschinelle Arbeit in Minuten und lässt das
menschliche Urteilsvermögen dort, wo es hingehört: bei der Sichtung.

## Screenshots

1. **Import** — Projekt, Modus & Preset, Galerie mit Status-Badges:
   ![Import](docs/screenshots/01_import.png)
2. **Vorsortierung** — gemessene Merkmale, Schwellwerte, Entscheidungen:
   ![Vorsortierung](docs/screenshots/02_presort.png)
3. **Sichtung** — Galerie mit Statusrändern, Filter, Abdeckungs-Statistik:
   ![Sichtung](docs/screenshots/03_review.png)
4. **Detailansicht** — Metriken, VLM-Begründung, 100-%-Ausschnitt:
   ![Detailansicht](docs/screenshots/03b_detail.png)
5. **Captioning & Export** — Triggerwort, Profile, Editor:
   ![Captioning & Export](docs/screenshots/04_captioning.png)

Keine Bilder zur Hand? `python tools/demo.py` erzeugt ein Demo-Projekt
(40 synthetische Bilder inkl. Duplikaten, Unschärfe und kleinen) zum
Laden in Tab 1.

## Wo LoRA Loom steht

Es gibt Nachbarn — z. B. [Facet](https://fourstudio.co), das
*synthetische* Charakter-Bildsätze aus Gesichts-/Körperreferenzen
**erzeugt** (Cloud-Dienst), und das [Dataset-Curation-Tool von
x-CK-x](https://github.com/x-CK-x/Dataset-Curation-Tool), eine breite
lokale Kuratierungs-/Tagging-Werkbank. Keiner von beiden deckt
unseres Wissens die komplette Kette für **reale** Bilderpools in
einem lokalen Ablauf ab: Import → Duplikat-/Qualitäts-Vorsortierung →
Ähnlichkeits-Clustering → VLM-Bewertung → interaktive Sichtung →
Captioning → skalierter Trainings-Export.

LoRA Loom ist kein Bild-Generator und keine Universal-Werkbank — es
ist der Fünf-Schritte-Weg von hunderten rohen Bildern zu einem
trainierbaren, captionten Datensatz. Besonderheiten: der
Dokumentations-Modus `medical_strict` (Realismus vor Ästhetik,
Erhalt individueller Merkmale wie Tattoos oder Narben,
Körperteil-/Objekt-Abdeckungs-Matrix) und Zielmodell-Caption-Profile.

## Features (Kurzübersicht)

1. **Import**: rekursiver Ordner-Scan, SHA-256, EXIF-Orientierung,
   Thumbnails; nicht-destruktiv (Originale werden nie verändert).
2. **Automatische Vorsortierung**:
   - exakte Duplikate (SHA-256), Beinahe-Duplikate (pHash)
   - technische Qualität: Laplace-Schärfe (global + Motivmitte),
     Mindestauflösung, Belichtung, Kontrast, Upscaling-Verdacht
   - semantisches Clustering über CLIP-Embeddings (CPU) mit
     Vertreter-Vorschlag und einstellbarer Bilder-Pro-Cluster-Annahme
   - Vision-LLM-Bewertung als striktes JSON (Schema-validiert,
     Retries, Cache) — Charakter-, Stil- oder Objekt-Modus
   - Gesamtentscheidung: `auto_keep` / `auto_reject` / `auto_review`
     mit maschinenlesbarem Grund; Schwellwerte per Slider anpassbar —
     **ohne Neuberechnung**
3. **Sichtung**: Badge-Galerie (Statusränder), Filter/Sortierung,
   Cluster-Ansicht, Detailansicht mit Metriken + VLM-Begründung +
   100%-Ausschnitt, Batch-Aktionen, manuelle Overrides (haben immer
   Vorrang, überleben Neustart), Abdeckungs-Statistik.
4. **Captioning + Export**: Triggerwort-Validierung, Zielmodell-Profile
   (YAML, erweiterbar), Vorschau vor dem Batch, Caption-Editor mit
   Suchen/Ersetzen, Export als Bild/`.txt`-Paare +
   `dataset_manifest.json`, optional Kohya-Struktur.

### Dokumentations-Modus (`medical_strict`)

Für Charakter-/Objekt-LoRAs, bei denen Realismus vor Ästhetik geht
(z. B. medizinisch-wissenschaftliche Dokumentation): fotorealistische
Bilder werden bevorzugt (`non_photographic`-Erkennung), individuelle
Merkmale (Male, Narben, Tattoos / Dellen, Schäden, seltene Ausstattung)
werden erfasst und **niemals** als redundant verworfen
(`distinct_feature`), und die GUI zeigt eine **Abdeckungs-Matrix**
(Körperteile / Objektansichten); Bilder, die eine Lücke füllen,
bekommen `coverage_boost`.

## Installation

```powershell
# Python 3.11+ benötigt
git clone https://github.com/GPL1967/lora-loom.git
cd lora-loom
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Optional (nur für semantisches Clustering): ein CLIP-Modell wird beim
ersten Bedarf einmalig von HuggingFace geladen und lokal gecacht.
Bilddaten verlassen zu keinem Zeitpunkt den Rechner. `open_clip_torch`
ist optional; ohne Installation wird `sentence-transformers`
(CLIP ViT-B-32) verwendet.

## Start

```powershell
python app.py
# Browser: http://127.0.0.1:7860
```

## Konfiguration (`config.yaml`)

- `vlm.endpoint / api_key / model / timeout_seconds / max_retries /
  parallel_requests / image_max_side / use_mock` — der lokale
  Vision-LLM-Server (LM Studio, llama.cpp, vLLM, …) muss eine
  OpenAI-kompatible Chat-Completions-API anbieten.
  **`use_mock: true`** aktiviert einen deterministischen Mock-Client —
  die gesamte Pipeline ist damit ohne Modellserver testbar.
- `quality.*` — Standard-Schwellwerte (im Projekt per Slider über
  schreibbar; Preset `medical_strict` verschärft sie).
- `clustering.*` — Ähnlichkeitsschwelle, Bilder pro Cluster, Gerät
  (empfohlen: `cpu`, da das große VLM den VRAM belegt).
- `export.*` — Export-Vorgaben.

Projekt-spezifische Einstellungen (Modus, Preset, Schwellwert-Overrides,
Triggerwort, Profil, Captions) liegen in der **Projektdatenbank**
(`project.db`) und overriden die Config.

## Arbeitsablauf

1. **Tab 1 – Import**: Projekt anlegen/laden, Modus
   (Charakter/Stil/**Objekt**) und Preset wählen, im Objekt-Modus den
   Objekt-Typ eintragen, Bilderordner angeben, Import starten.
2. **Tab 2 – Vorsortierung**:
   1. „Merkmale messen" (Cache-aware, fortsetzbar)
   2. „Regeln anwenden" (jederzeit wiederholbar, auch nach Slider-
      Änderung — ohne Neuberechnung)
   3. „Ähnliche/Redundante gruppieren" (Embeddings; Vertreter wählbar)
   4. „VLM-Bewertung" (Endpoint prüfen oder Mock aktivieren)
3. **Tab 3 – Sichtung**: filtern, Bilder anklicken (Detailansicht),
   behalten/verwerfen/zurück auf auto, Batch-Aktionen auf die
   gefilterte Liste, „Auswahl bestätigen".
4. **Tab 4 – Captioning & Export**: Triggerwort + Profil + Länge,
   **erst Vorschau**, dann Batch; Editor mit Suchen/Ersetzen; Export
   mit Manifest.

## Robustheit

- Lange Jobs laufen im Hintergrund mit Fortschritt und Abbrechen-Button.
- **Resume**: importierte/gemessene/bewertete/captionte Bilder werden
  übersprungen (Cache pro Dateihash bzw. DB-Status).
- Einzelbild-Fehler (kaputte Datei, VLM-Timeout) brechen nichts ab —
  sie werden geloggt und im UI markiert (⚠).

## Tests

```powershell
python tests\run_all.py    # alles (8 Test-Dateien)
```

## Annahmen (getroffen und dokumentiert)

- **Tastaturkürzel**: Gradio 6 bietet keine stabilen globalen
  Tastatur-Events für Galerien; stattdessen große Buttons.
- **Batch-Aktionen** wirken auf die aktuell **gefilterte** Liste.
- **Embedding-Modell**: einmaliger Download beim ersten Clustering
  (danach offline).
- **moss_image-Mehrfach-Captions**: Profil-Metadaten vorhanden;
  automatische Variantenerzeugung als geplanter Ausbau.

## Oberflächensprache

Die UI ist zweisprachig (**Englisch / Deutsch**) über Grawas
eingebautes i18n: Sie folgt automatisch der **Browser-Sprache**.
Englische Browser sehen Englisch, deutsche Browser Deutsch. Alle
UI-Texte liegen in `ui/i18n.py` (126 Schlüssel, en/de) — eine dritte
Sprache ist ein einziger neuer Wörterbuch-Eintrag.

## Privacy

- Keine Telemetrie, keine Analytik (ausdrücklich deaktiviert).
- Keine Cloud-Dienste. Einzige ausgehende Verbindungen: der konfigurierte
  lokale VLM-Endpoint und (einmalig, für Clustering) der
  HuggingFace-Modell-Download.