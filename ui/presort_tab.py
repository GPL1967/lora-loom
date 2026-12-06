"""Tab 2: Technische Vorsortierung (Meilenstein 2).

- Button "Merkmale messen" (Cache-aware, nur Neues wird gemessen)
- Button "Regeln anwenden" (Neubewertung OHNE Neuberechnung)
- Schwellwert-Slider (in der Projektdatenbank gespeichert)
- Statusverteilung als Tabelle

Das aktuelle Projekt kommt aus ``runner.current_project()`` (in Tab 1
geladen). Beim Öffnen des Tabs werden Slider und Tabelle synchronisiert.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import gradio as gr

from core.jobs import JobRunner
from core.project import Project
from core.presort import Thresholds

log = logging.getLogger(__name__)


def _load_thresholds(project: Optional[Project], cfg: dict) -> dict:
    """Aktuelle Schwellwerte: Config/Preset-Defaults + DB-Override."""
    preset = project.preset if project else "standard"
    t = Thresholds.from_config(cfg, preset)
    overrides = project.get_setting("thresholds", {}) if project else {}
    base = t.__dict__.copy()
    for k, v in (overrides or {}).items():
        if k in base and v is not None:
            base[k] = v
    return base


def _status_table(project: Optional[Project]) -> str:
    if project is None:
        return "Kein Projekt geladen. Bitte zuerst in Tab 1 ein Projekt laden."
    rows = project.conn.execute(
        """SELECT COALESCE(reason_code, '(kein Grund)') AS code,
                  status, COUNT(*) AS n
           FROM images WHERE import_error IS NULL
           GROUP BY status, reason_code ORDER BY n DESC"""
    ).fetchall()
    lines = ["| Status | Grund | Anzahl |", "|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['status']} | {r['code']} | {r['n']} |")
    if len(rows) == 0:
        lines.append("| – | (noch keine Bilder) | 0 |")
    return "\n".join(lines)


def _cluster_table(project: Optional[Project]) -> str:
    """Tabelle aller Cluster mit Vertreter und Mitgliederzahl."""
    if project is None:
        return ""
    rows = project.conn.execute(
        """SELECT cluster_id, COUNT(*) AS n,
                  SUM(CASE WHEN status = 'auto_reject'
                            AND reason_code = 'redundant'
                           THEN 1 ELSE 0 END) AS redundant
           FROM images WHERE cluster_id IS NOT NULL
           GROUP BY cluster_id ORDER BY cluster_id"""
    ).fetchall()
    if not rows:
        return "Noch keine Cluster. Erst Button 3 (Gruppieren) ausführen."
    lines = ["| Cluster | Bilder | davon redundant | Vertreter |",
             "|---|---|---|---|"]
    for r in rows:
        rep = project.conn.execute(
            """SELECT path FROM images WHERE cluster_id = ?
               AND (manual_override IS NULL)
               ORDER BY COALESCE(sharpness, 0) DESC LIMIT 1""",
            (r["cluster_id"],),
        ).fetchone()
        rep_name = Path(rep["path"]).name if rep else "–"
        lines.append(
            f"| {r['cluster_id']} | {r['n']} | {r['redundant']} "
            f"| {rep_name} |"
        )
    return "\n".join(lines)


def _run_rating(project: Project, cfg: dict, cancel_flag: Any,
                use_mock: bool):
    """Job-Wrapper: VLM-Bewertung aller unbewerteten Bilder."""
    from core.rating import run_vlm_rating

    cfg_local = dict(cfg)
    cfg_local.setdefault("vlm", {})["use_mock"] = bool(use_mock)
    db_job = project.start_job("rating", 0)
    stats = run_vlm_rating(project, cfg_local, cancel_flag, db_job)
    return stats


def _run_cluster(project: Project, cfg: dict, cancel_flag: Any):
    """Job-Wrapper: Embeddings + Clustering."""
    from core.clustering import build_clusters, compute_embeddings

    db_job = project.start_job("cluster", 0)
    stats_emb = compute_embeddings(project, cfg, cancel_flag, db_job)
    if cancel_flag():
        return {"cancelled": True}
    stats_cl = build_clusters(project, cfg, cancel_flag, None)
    project.finish_job(db_job, "done",
                       f"Embeddings: {stats_emb}; Cluster: {stats_cl}")
    return {"embeddings": stats_emb, "clusters": stats_cl}


def _run_presort(
    project: Project,
    cfg: dict,
    cancel_flag: Any,
    measure: bool,
):
    """Job-Wrapper: misst (optional) und wendet Regeln an."""
    from core.dedupe import mark_exact_duplicates
    from core.presort import apply_decision_rules, compute_technical_features

    db_job = project.start_job("presort", 0)
    thresholds = _load_thresholds(project, cfg)
    t = Thresholds(**{k: thresholds[k] for k in Thresholds.__dataclass_fields__})
    if measure:
        compute_technical_features(project, t, cancel_flag, db_job)
        if cancel_flag():
            return {"cancelled": True}
        mark_exact_duplicates(project)
    decisions = apply_decision_rules(project, t, cancel_flag, None)
    project.finish_job(db_job, "done", str(decisions))
    return decisions


PROVIDER_PRESETS = {
    "LM Studio": "http://127.0.0.1:1234/v1",
    "llama.cpp server": "http://127.0.0.1:8080/v1",
    "vLLM": "http://127.0.0.1:8000/v1",
    "AnythingLLM": "http://127.0.0.1:3001/v1",
}


def build_presort_tab(runner: JobRunner, cfg: dict) -> dict[str, Any]:
    """Baut den Vorsortierungs-Tab (innerhalb eines gr.Tab-Kontexts)."""
    # ---------------- VLM-Verwaltung ----------------
    with gr.Accordion("VLM-Verbindung: Provider, Endpoint und Modell "
                      "wählen", open=False):
        provider_dd = gr.Dropdown(
            choices=[*PROVIDER_PRESETS.keys(), "Eigene Adresse"],
            label="Provider (setzt nur die Adresse — Modell frei wählbar)",
            value=None,
        )
        endpoint_box = gr.Textbox(
            label="Endpoint (OpenAI-kompatibel, immer LOKAL)",
            value=str(cfg.get("vlm", {}).get("endpoint", "")),
        )
        apikey_box = gr.Textbox(
            label="API-Key (lokal meist egal)", type="password",
            value=str(cfg.get("vlm", {}).get("api_key", "")),
        )
        model_dd = gr.Dropdown(
            choices=[], label="Modell",
            value=str(cfg.get("vlm", {}).get("model", "")),
            allow_custom_value=True,
            info="Mit 'Modelle vom Server laden' die Liste fuellen - "
                 "oder Namen manuell eintippen",
        )
        with gr.Row():
            load_models_btn = gr.Button("Modelle vom Server laden")
            save_vlm_btn = gr.Button("VLM-Einstellungen speichern",
                                     variant="primary")
        vlm_save_md = gr.Markdown("")

    status_md = gr.Markdown(_status_table(None))

    with gr.Accordion("Schwellwerte (anpassbar, ohne Neuberechnung)",
                      open=False):
        s_min_side = gr.Slider(256, 2048, step=32, value=512,
                               label="Mindestauflösung (kürzeste Kante, px)")
        s_sharp = gr.Slider(5, 500, step=5, value=60,
                            label="Schärfe-Schwelle (Laplace-Varianz)")
        s_exp_min = gr.Slider(0, 100, step=1, value=15,
                              label="Belichtung min (Ø-Helligkeit)")
        s_exp_max = gr.Slider(150, 255, step=1, value=240,
                              label="Belichtung max (Ø-Helligkeit)")
        s_contrast = gr.Slider(0, 60, step=1, value=12,
                               label="Kontrast min (Standardabweichung)")
        s_hamming = gr.Slider(0, 32, step=1, value=6,
                              label="pHash-Distanz für Beinahe-Duplikate")
        save_btn = gr.Button("Schwellwerte speichern")
        saved_md = gr.Markdown("")

    with gr.Row():
        measure_btn = gr.Button("1) Merkmale messen (Cache-aware)",
                                variant="primary")
        decide_btn = gr.Button("2) Regeln anwenden (ohne Neuberechnung)")
        cancel_btn = gr.Button("Abbrechen")
    progress_md = gr.Markdown("Kein Job aktiv.")
    with gr.Row():
        cluster_btn = gr.Button(
            "3) Ähnliche/Redundante gruppieren (Embeddings)",
            variant="primary",
        )
        keep_per_cluster = gr.Slider(
            1, 10, step=1, value=1,
            label="Bilder pro Cluster behalten (Diversität)",
        )
    cluster_md = gr.Markdown(_cluster_table(None) or "Noch keine Cluster.")
    with gr.Row():
        rating_btn = gr.Button("4) VLM-Bewertung", variant="primary")
        mock_cb = gr.Checkbox(
            label="Mock-VLM verwenden (ohne Server testbar)",
            value=bool(cfg.get("vlm", {}).get("use_mock", False)),
        )
    refresh_btn = gr.Button("Übersicht aktualisieren")
    timer = gr.Timer(value=2.0, active=False)

    sliders = [s_min_side, s_sharp, s_exp_min, s_exp_max, s_contrast,
               s_hamming]

    # ---------------- Callbacks ----------------

    def sync():
        """Slider + Tabelle + Timer vom aktuellen Projekt füllen."""
        project = runner.current_project()
        t = _load_thresholds(project, cfg)
        return (
            _status_table(project),
            gr.update(value=int(t["min_side_px"])),
            gr.update(value=float(t["sharpness_threshold"])),
            gr.update(value=float(t["exposure_min"])),
            gr.update(value=float(t["exposure_max"])),
            gr.update(value=float(t["contrast_min"])),
            gr.update(value=int(t["hamming_threshold"])),
            gr.update(active=runner.active("presort")),
        )

    def on_measure():
        project = runner.current_project()
        if project is None:
            raise gr.Error("Zuerst in Tab 1 ein Projekt laden.")
        ok, msg = runner.start(
            "presort", _run_presort, project=project, cfg=cfg, measure=True,
        )
        return gr.update(active=ok), msg

    def on_decide():
        project = runner.current_project()
        if project is None:
            raise gr.Error("Zuerst in Tab 1 ein Projekt laden.")
        ok, msg = runner.start(
            "presort", _run_presort, project=project, cfg=cfg, measure=False,
        )
        return gr.update(active=ok), msg

    def on_cluster(keep_per: int):
        project = runner.current_project()
        if project is None:
            raise gr.Error("Zuerst in Tab 1 ein Projekt laden.")
        project.set_setting("keep_per_cluster", int(keep_per))
        cfg_local = dict(cfg)
        cfg_local.setdefault("clustering", {})["keep_per_cluster"] = \
            int(keep_per)
        ok, msg = runner.start(
            "cluster", _run_cluster, project=project, cfg=cfg_local,
        )
        return gr.update(active=ok), msg

    def on_rating(use_mock: bool):
        project = runner.current_project()
        if project is None:
            raise gr.Error("Zuerst in Tab 1 ein Projekt laden.")
        ok, msg = runner.start(
            "rating", _run_rating, project=project, cfg=cfg,
            use_mock=use_mock,
        )
        return gr.update(active=ok), msg

    def on_cancel():
        cancelled = (runner.cancel("presort") or runner.cancel("cluster")
                     or runner.cancel("rating"))
        return "Abbruch angefordert …" if cancelled else "Kein Job aktiv."

    def poll():
        """Timer: Jobtext + Tabellen aktualisieren, Timer aus bei Ende."""
        project = runner.current_project()
        active_kind = next(
            (k for k in ("presort", "cluster", "rating")
             if runner.active(k)),
            None,
        )
        return (
            runner.status_text(active_kind) if active_kind
            else "Kein Job aktiv.",
            _status_table(project),
            _cluster_table(project),
            gr.update(active=active_kind is not None),
        )

    def on_refresh():
        project = runner.current_project()
        return _status_table(project), _cluster_table(project)

    def on_save(min_side, sharp, exp_min, exp_max, contrast, hamming):
        project = runner.current_project()
        if project is None:
            raise gr.Error("Zuerst ein Projekt laden.")
        project.set_setting("thresholds", {
            "min_side_px": int(min_side),
            "sharpness_threshold": float(sharp),
            "exposure_min": float(exp_min),
            "exposure_max": float(exp_max),
            "contrast_min": float(contrast),
            "hamming_threshold": int(hamming),
        })
        return ("✅ Gespeichert. Der Button 'Regeln anwenden' nutzt jetzt "
                "diese Werte — ohne Neuberechnung.")

    # ---------------- VLM-Verwaltungs-Callbacks ----------------

    def on_provider(name: Optional[str]):
        if not name or name == "Eigene Adresse":
            return gr.update()
        return gr.update(value=PROVIDER_PRESETS[name])

    def on_load_models(endpoint: str):
        """Fragt /models des lokalen Servers ab und füllt das Dropdown."""
        import httpx
        ep = (endpoint or "").strip().rstrip("/")
        if not ep:
            raise gr.Error("Bitte Endpoint angeben.")
        try:
            r = httpx.get(f"{ep}/models", timeout=10)
        except Exception as exc:  # noqa: BLE001
            raise gr.Error(f"Server nicht erreichbar: {exc}") from exc
        if r.status_code != 200:
            raise gr.Error(f"Server antwortete mit HTTP {r.status_code}")
        try:
            ids = [m.get("id") for m in r.json().get("data", [])
                   if m.get("id")]
        except Exception:  # noqa: BLE001
            ids = []
        if not ids:
            return (gr.update(),
                    "⚪ Server erreichbar, aber keine Modellliste "
                    "geliefert — Modellnamen bitte manuell eintippen.")
        return (gr.update(choices=ids, value=ids[0]),
                f"🟢 {len(ids)} Modell(e) gefunden — eines auswählen "
                "oder eintippen, dann speichern.")

    def on_save_vlm(endpoint: str, apikey: str, model: str):
        from core.config import save_config
        v = cfg.setdefault("vlm", {})
        v["endpoint"] = (endpoint or "").strip()
        v["api_key"] = apikey or ""
        v["model"] = (model or "").strip()
        try:
            save_config(cfg)
            return ("✅ Gespeichert (config.yaml + laufende Sitzung). "
                    "Alle künftigen VLM-Jobs nutzen dieses Modell.")
        except OSError as exc:
            return (f"⚠️ Nur für diese Sitzung übernommen "
                    f"(config.yaml nicht schreibbar: {exc})")

    provider_dd.change(on_provider, provider_dd, endpoint_box)
    load_models_btn.click(on_load_models, endpoint_box,
                          [model_dd, vlm_save_md])
    save_vlm_btn.click(on_save_vlm,
                       [endpoint_box, apikey_box, model_dd], vlm_save_md)

    # ---------------- Verdrahtung ----------------
    save_btn.click(
        on_save, sliders, saved_md,
    )
    measure_btn.click(on_measure, None, [timer, progress_md])
    decide_btn.click(on_decide, None, [timer, progress_md])
    cluster_btn.click(on_cluster, keep_per_cluster, [timer, progress_md])
    rating_btn.click(on_rating, mock_cb, [timer, progress_md])
    cancel_btn.click(on_cancel, None, progress_md)
    refresh_btn.click(on_refresh, None, [status_md, cluster_md])
    timer.tick(poll, None, [progress_md, status_md, cluster_md, timer])

    return dict(
        status_md=status_md,
        sliders=sliders,
        sync=sync,
        on_refresh=on_refresh,
        timer=timer,
    )