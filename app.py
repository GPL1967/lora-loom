"""LoRA Dataset GUI – Einstiegspunkt.

Start:  ``python app.py``  (danach im Browser: http://127.0.0.1:7860)

Alles läuft lokal/offline; einzige erlaubte Netzwerkverbindung ist der
in ``config.yaml`` konfigurierte lokale VLM-Endpoint.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))

# Offline-Garantie: Gradio-Telemetrie/Analytics abschalten, damit keine
# Verbindungen außer zum konfigurierten lokalen VLM-Endpoint entstehen.
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import gradio as gr  # noqa: E402

from core.config import load_config  # noqa: E402
from core.jobs import JobRunner  # noqa: E402
from ui.caption_tab import build_caption_tab  # noqa: E402
from ui.import_tab import build_import_tab  # noqa: E402
from ui.presort_tab import build_presort_tab  # noqa: E402
from ui.review_tab import build_review_tab  # noqa: E402

log = logging.getLogger("lora_dataset_gui")


def setup_logging(cfg: dict) -> None:
    level = getattr(logging, str(cfg["logging"].get("level", "INFO")).upper(),
                    logging.INFO)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    log_file = APP_DIR / cfg["logging"].get("file", "logs/app.log")
    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    except OSError as exc:  # z. B. schreibgeschützt/gesperrtes Verzeichnis
        # Ausweich-Log im Benutzer-Temp, damit die App trotzdem startet
        import tempfile
        fallback_dir = Path(tempfile.gettempdir()) / "lora_dataset_gui_logs"
        try:
            fallback_dir.mkdir(parents=True, exist_ok=True)
            handlers.append(logging.FileHandler(
                fallback_dir / "app.log", encoding="utf-8"))
            print(f"Hinweis: Log weicht aus nach {fallback_dir} ({exc})")
        except OSError:
            print(f"Warnung: Logging-Datei nicht beschreibbar: {exc}")
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )


def build_ui() -> gr.Blocks:
    cfg = load_config()
    projects_dir = APP_DIR / cfg["paths"]["projects_dir"]
    try:
        projects_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        # Ordner bei gesperrtem Projektordner in TEMP ausweichen
        import tempfile
        projects_dir = Path(tempfile.gettempdir()) / "lora_dataset_gui" \
            / cfg["paths"]["projects_dir"]
        projects_dir.mkdir(parents=True, exist_ok=True)
        print(f"Hinweis: Projektordner weicht aus nach {projects_dir} "
              f"({exc})")
    runner = JobRunner()

    with gr.Blocks(title="LoRA Loom") as demo:
        gr.Markdown(
            "# 🧵 LoRA Loom\n"
            "Webe aus einem großen, unsortierten Bilderpool einen sauberen, "
            "getaggten LoRA-Trainingsdatensatz. **Alles läuft lokal und "
            "offline.**"
        )
        with gr.Row():
            vlm_status = gr.Markdown("VLM-Status: *noch nicht geprüft*")
            check_vlm_btn = gr.Button("VLM-Server prüfen", size="sm")

        with gr.Tabs():
            with gr.Tab("1 · Import"):
                import_comp = build_import_tab(runner, projects_dir)

            with gr.Tab("2 · Vorsortierung") as tab_presort:
                gr.Markdown(
                    "## Technische Vorsortierung\n"
                    "1. **Merkmale messen** (Schärfe, Belichtung, Kontrast, "
                    "pHash; bereits Gemessene werden übersprungen)\n"
                    "2. **Regeln anwenden** (Statusvergabe; jederzeit "
                    "wiederholbar, auch nach Slider-Änderung — ohne "
                    "Neuberechnung)"
                )
                presort = build_presort_tab(runner, cfg)
                # Slider/Tabelle aktualisieren, wenn der Tab geöffnet wird
                tab_presort.select(
                    presort["sync"], None,
                    [presort["status_md"], *presort["sliders"],
                     presort["timer"]],
                )

            with gr.Tab("3 · Sichtung") as tab_review:
                gr.Markdown(
                    "## Sichtung\n"
                    "Bilder anklicken öffnet die Detailansicht "
                    "(Metriken, VLM-Begründung, 100%-Ausschnitt). "
                    "Batch-Aktionen wirken auf die aktuell gefilterte "
                    "Liste. Manuelle Entscheidungen haben immer Vorrang."
                )
                review_comp = build_review_tab(runner)
                # Liste + Filter + Statistik laden, wenn der Tab geöffnet wird
                tab_review.select(
                    review_comp["load_all"], None,
                    review_comp["load_all_outputs"],
                )

            with gr.Tab("4 · Captioning & Export"):
                gr.Markdown(
                    "## Captioning\n"
                    "Triggerwort setzen, Profil wählen, **zuerst Vorschau** "
                    "an Beispielbildern prüfen, dann Batch über alle "
                    "behaltenen Bilder. Danach im Editor kontrollieren "
                    "und bei Bedarf Suchen/Ersetzen."
                )
                caption_comp = build_caption_tab(runner, cfg)

        def check_vlm():
            from core.vlm_client import make_client

            client = make_client(cfg)
            ok, msg = client.healthcheck()
            icon = "🟢" if ok else "🔴"
            return (
                f"VLM-Status: {icon} {msg} — Endpoint: "
                f"`{cfg['vlm']['endpoint']}`, Modell: "
                f"`{cfg['vlm'].get('model', '?')}`"
            )

        check_vlm_btn.click(check_vlm, None, vlm_status)

    demo.cfg = cfg  # für spätere Tabs zugreifbar
    return demo


def main() -> None:
    cfg = load_config()
    setup_logging(cfg)
    log.info("Starte LoRA Dataset GUI …")
    demo = build_ui()
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=False,
        show_error=True,
    )


if __name__ == "__main__":
    main()