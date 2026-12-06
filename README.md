# 🧵 LoRA Loom

**Weave a large, unsorted image pool into a clean, captioned LoRA
training dataset — fully offline and local.**

For **character LoRAs** (people), **style LoRAs** (image language) and
**object LoRAs** (a specific object, e.g. a car model). The only
network connection ever made is to your own local vision-LLM endpoint.

[Deutsche Anleitung](README_DE.md) · [MIT License](LICENSE)

## Why this exists

Curating LoRA training sets by hand means hundreds of hours of
clicking: spotting duplicates, rejecting blurry shots, checking that
angles and body parts (or object views) are covered, writing captions.
LoRA Loom does the mechanical work in minutes and keeps human judgment
where it belongs: the review step.

## Screenshots

1. **Import** — project, mode & preset, gallery with status badges:
   ![Import](docs/screenshots/01_import.png)
2. **Pre-sorting** — measured features, thresholds, decisions:
   ![Pre-sorting](docs/screenshots/02_presort.png)
3. **Review** — status-border gallery, filters, coverage stats:
   ![Review](docs/screenshots/03_review.png)
4. **Detail view** — metrics, VLM reasoning, 100 % crop:
   ![Detail view](docs/screenshots/03b_detail.png)
5. **Captioning & Export** — trigger word, profiles, editor:
   ![Captioning & Export](docs/screenshots/04_captioning.png)

No images handy? Run `python tools/demo.py` — it creates a demo
project (40 synthetic images incl. duplicates, blur and small ones)
that you can load in Tab 1.

## Where LoRA Loom fits

Adjacent projects exist — e.g. [Facet](https://fourstudio.co), which
*generates* synthetic character image sets from face/body references
(cloud service), and [x-CK-x's Dataset-Curation-Tool](https://github.com/x-CK-x/Dataset-Curation-Tool),
a broad local curation/tagging workbench. To our knowledge, none of
them covers the full chain for **real** image pools in one local flow:
import → duplicate/quality pre-sort → similarity clustering → VLM
rating → interactive review → captioning → scaled training export.

LoRA Loom is not an image generator and not a general workbench — it
is a five-step path from hundreds of raw images to a trainable,
captioned dataset. Its distinguishing traits: a documentation-grade
`medical_strict` mode (realism over aesthetics, preservation of
individual marks such as tattoos or scars, body-part/object coverage
matrix) and target-model caption profiles.

## Features

1. **Import**: recursive folder scan, SHA-256, EXIF orientation,
   thumbnails; non-destructive (originals are never touched).
2. **Automatic pre-sorting**:
   - exact duplicates (SHA-256), near-duplicates (pHash)
   - technical quality: Laplace sharpness (global + subject center),
     minimum resolution, exposure, contrast, upscale suspicion
   - semantic clustering over CLIP embeddings (CPU) with proposed
     cluster representatives and configurable keep-per-cluster
   - vision-LLM rating as strict JSON (schema-validated, retries,
     cache) — character, style or object mode
   - rule-based overall decision: `auto_keep` / `auto_reject` /
     `auto_review` with machine-readable reasons; thresholds adjustable
     via sliders — **without recomputation**
3. **Review**: badge gallery (status borders), filters/sorting,
   cluster view, detail view with metrics + VLM reasoning + 100% crop,
   batch actions, manual overrides (always win, survive restarts),
   coverage statistics.
4. **Captioning + Export**: trigger-word validation, target-model
   profiles (YAML, extensible), preview before the batch, caption
   editor with search/replace, export as image/`.txt` pairs +
   `dataset_manifest.json`, optional Kohya folder structure.

### Documentation-grade mode (`medical_strict`)

For character/object LoRAs where realism beats aesthetics (e.g.
medical-scientific documentation): photorealistic images are
preferred (`non_photographic` detection), individual distinguishing
marks (moles, scars, tattoos / dents, damage, rare equipment) are
captured and **never** dropped as redundant (`distinct_feature`), and
the GUI shows a **coverage matrix** (body parts / object views);
images filling a gap get `coverage_boost`.

### Bring your own vision model

Nothing is hard-coded to one model. In Tab 2 ("VLM connection") you
pick provider (LM Studio, llama.cpp, vLLM, AnythingLLM, or a custom
address), endpoint, API key and model. The **"Load models from
server"** button queries your server's `/models` endpoint and lists
every vision model it offers. A deterministic **mock client**
(`use_mock: true`) makes the whole pipeline testable without any
server.

## Installation

```bash
# requires Python 3.11+
git clone https://github.com/GPL1967/lora-loom.git
cd lora-loom
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Optional (semantic clustering only): a CLIP model is downloaded once
from HuggingFace on first use and cached locally afterwards. Image
data never leaves your machine. `open_clip_torch` is optional; without
it, `sentence-transformers` (CLIP ViT-B-32) is used.

## Start

```bash
python app.py
# browser: http://127.0.0.1:7860
```

## Configuration (`config.yaml`)

- `vlm.endpoint / api_key / model / timeout_seconds / max_retries /
  parallel_requests / image_max_side / use_mock` — your local
  vision-LLM server (LM Studio, llama.cpp, vLLM, …) with an
  OpenAI-compatible chat-completions API.
- `quality.*` — default thresholds (per-project overrides via sliders;
  the `medical_strict` preset tightens them).
- `clustering.*` — similarity threshold, images per cluster, device
  (recommended: `cpu`, since the big VLM occupies the VRAM).
- `export.*` — export defaults.

Per-project settings (mode, preset, threshold overrides, trigger word,
profile, captions) live in the **project database** (`project.db`)
and override the config.

## Workflow

1. **Tab 1 – Import**: create/load a project, choose mode
   (character/style/object) and preset, set the object type in object
   mode, point at your image folder, start import.
2. **Tab 2 – Pre-sorting**:
   1. "Measure features" (cache-aware, resumable)
   2. "Apply rules" (rerunnable anytime, even after slider changes —
      no recomputation)
   3. "Group similar/redundant" (embeddings; representative choice)
   4. "VLM rating" (check connection or enable mock)
3. **Tab 3 – Review**: filter, click images (detail view),
   keep/reject/reset-to-auto, batch actions on the filtered list,
   "Confirm selection".
4. **Tab 4 – Captioning & Export**: trigger word + profile + length,
   **preview first**, then batch; editor with search/replace; export
   with manifest.

## Robustness

- Long jobs run in the background with progress and a cancel button.
- **Resume**: already imported/measured/rated/captioned images are
  skipped (cache per file hash / DB status).
- Per-image errors (broken file, VLM timeout) never abort a run —
  they are logged and marked in the UI (⚠).
- Raw VLM responses in debug mode: `logging.debug_vlm_raw: true`.

## Tests

```bash
python tests/run_all.py    # everything (8 test files)
```

Individual: `test_smoke.py` (import), `test_presort.py` (rules),
`test_clustering.py`, `test_rating.py` (mock VLM), `test_review.py`,
`test_captioning.py`, `test_export.py`, `test_scale.py` (230-image
mixed pool).

## Assumptions (documented)

- **Keyboard shortcuts** (arrows/K/R): Gradio 6 has no stable global
  keyboard events for galleries; large buttons in the detail view are
  used instead.
- **Batch actions** act on the currently **filtered** list (multi-select
  via Ctrl-click is not reliably available in Gradio 6) —
  workflow-equivalent: filter → act on all shown.
- **Embedding model**: one-time download on first clustering run
  (offline afterwards). Unavoidable, since CLIP weights are required.
- **moss_image multi-captions**: the profile carries
  `multi_caption`/`separator` metadata; automatic variant generation
  (detailed + short) is a planned extension — single-caption export
  works for all profiles.
- **Upscale heuristic**: deliberately simple (large resolution + low
  edge energy), only an `auto_review` hint.

## Project structure

```
lora-loom/
├── app.py               # Gradio entry point, tab layout
├── config.yaml          # defaults (endpoint, thresholds, paths)
├── core/
│   ├── project.py       # project/DB (SQLite), jobs, cache
│   ├── importer.py      # scan, hashing, thumbnails
│   ├── quality.py       # sharpness, resolution, exposure
│   ├── presort.py       # measurement + rule decision
│   ├── dedupe.py        # SHA/pHash duplicates
│   ├── clustering.py    # embeddings + clustering
│   ├── vlm_client.py    # OpenAI-compatible client + mock
│   ├── rating.py        # VLM rating + overall decision
│   ├── review.py        # review logic (filters, batch, coverage)
│   ├── captioning.py    # captioning + post-processing
│   ├── export.py        # export + manifest
│   ├── jobs.py          # background jobs
│   └── config.py        # config.yaml loader
├── ui/                  # one tab per phase
├── prompts/             # editable prompt templates
├── profiles/            # target-model profiles (YAML)
├── tests/
├── requirements.txt
├── README.md            # (this file, English)
└── README_DE.md         # German
```

## Interface language

The UI is bilingual (**English / German**) via Gradio's built-in
i18n: it automatically follows your **browser language**. English
browsers see English, German browsers see German. All user-facing
strings live in `ui/i18n.py` (126 keys, en/de) — adding a third
language is a matter of adding one dictionary.

## Privacy

- No telemetry, no analytics (explicitly disabled).
- No cloud services. The only outbound connections are to your
  configured local VLM endpoint and (once, for clustering) the
  HuggingFace model download.