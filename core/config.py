"""Laden und Speichern der appweiten config.yaml."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

log = logging.getLogger(__name__)

APP_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = APP_DIR / "config.yaml"


def load_config(path: Path | str = CONFIG_PATH) -> dict[str, Any]:
    """Liest config.yaml und liefert ein (mutierbares) Dict."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    # Defaults auffüllen, damit fehlende Schlüssel nichts brechen
    cfg.setdefault("vlm", {})
    cfg["vlm"].setdefault("endpoint", "http://127.0.0.1:1234/v1")
    cfg["vlm"].setdefault("api_key", "lm-studio")
    cfg["vlm"].setdefault("model", "")
    cfg["vlm"].setdefault("timeout_seconds", 120)
    cfg["vlm"].setdefault("max_retries", 2)
    cfg["vlm"].setdefault("parallel_requests", 2)
    cfg["vlm"].setdefault("image_max_side", 1024)
    cfg["vlm"].setdefault("use_mock", False)
    cfg.setdefault("quality", {})
    for key, val in {
        "preset": "standard",
        "min_side_px": 512,
        "sharpness_ref_side": 1024,
        "sharpness_threshold": 60.0,
        "sharpness_center_share": 0.6,
        "exposure_min": 15,
        "exposure_max": 240,
        "contrast_min": 12,
    }.items():
        cfg["quality"].setdefault(key, val)
    cfg.setdefault("near_duplicate", {}).setdefault(
        "hamming_threshold", 6
    )
    cfg.setdefault("clustering", {})
    for key, val in {
        "enabled": True,
        "method": "threshold_graph",
        "similarity_threshold": 0.90,
        "keep_per_cluster": 1,
        "device": "cpu",
        "embedding_model": "clip",
        "clip_model_name": "ViT-B-32",
        "clip_pretrained": "openai",
    }.items():
        cfg["clustering"].setdefault(key, val)
    cfg.setdefault("export", {})
    for key, val in {
        "default_target_side": 1024,
        "kohya_folder": False,
        "kohya_repeats": 1,
    }.items():
        cfg["export"].setdefault(key, val)
    cfg.setdefault("logging", {})
    cfg["logging"].setdefault("level", "INFO")
    cfg["logging"].setdefault("file", "logs/app.log")
    cfg["logging"].setdefault("debug_vlm_raw", False)
    cfg.setdefault("paths", {}).setdefault("projects_dir", "projects")
    return cfg


def save_config(cfg: dict[str, Any], path: Path | str = CONFIG_PATH) -> None:
    """Schreibt die Konfiguration zurück (lesbar, mit Kommentar-Verlust)."""
    path = Path(path)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, allow_unicode=True, sort_keys=False)
    log.info("Konfiguration gespeichert: %s", path)