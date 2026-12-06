"""Erzeugt ein Demo-Projekt mit synthetischen Bildern (Meilenstein: Doku).

Nutzen:  python tools/demo.py
Legt einen Bilderpool (inkl. Duplikaten, unscharfer und kleiner Bilder)
an und importiert/bewertet/captiont ihn mit dem Mock-VLM, sodass die
GUI sofort gefüllt startet — ideal für Screenshots und Erstausprobieren.

Alles bleibt lokal; es werden keine Originaldaten angefasst.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_DIR))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter  # noqa: E402

from core.captioning import CaptionSettings, run_caption_batch  # noqa: E402
from core.config import load_config  # noqa: E402
from core.dedupe import mark_exact_duplicates  # noqa: E402
from core.importer import import_folder  # noqa: E402
from core.presort import (  # noqa: E402
    Thresholds,
    apply_decision_rules,
    compute_technical_features,
)
from core.project import Project  # noqa: E402
from core.rating import run_vlm_rating  # noqa: E402

POOL = APP_DIR / "projects" / "demo_pool"
PROJECT = APP_DIR / "projects" / "demo"


def _base_image(seed: int) -> Image.Image:
    """Synthetisches 'Foto' mit Struktur (Haut-/Textur-Andeutung).

    Ausgabe 960x1280, damit auch das medical_strict-Preset
    (Mindestkante 768 px) besteht.
    """
    rng = np.random.default_rng(seed)
    arr = rng.integers(90, 190, (640, 480, 3), dtype=np.uint8)
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img)
    # "Kopf"- und "Rumpf"-Andeutung für plausible Motive
    d.ellipse([160, 60, 320, 220], fill=(210, 180, 160))
    d.rectangle([120, 220, 360, 600], fill=(70, 90, 140))
    d.ellipse([190, 110, 230, 150], fill=(60, 40, 30))
    d.ellipse([250, 110, 290, 150], fill=(60, 40, 30))
    return img.resize((960, 1280), Image.LANCZOS)


def main() -> int:
    if POOL.exists():
        shutil.rmtree(POOL)
    if PROJECT.exists():
        shutil.rmtree(PROJECT)
    POOL.mkdir(parents=True)

    # 30 "gute" Bilder, 5 Duplikate, 3 unscharf, 2 klein
    for i in range(30):
        _base_image(100 + i).save(POOL / f"shot_{i:02d}.jpg", quality=92)
    for i in range(5):
        shutil.copy(POOL / f"shot_{i:02d}.jpg", POOL / f"dup_{i:02d}.jpg")
    for i in range(3):
        _base_image(200 + i).filter(ImageFilter.GaussianBlur(7)).save(
            POOL / f"blur_{i:02d}.jpg", quality=92)
    for i in range(2):
        _base_image(300 + i).resize((160, 120)).save(POOL / f"small_{i:02d}.png")
    (POOL / "kaputt.jpg").write_bytes(b"kein bild")

    cfg = load_config()
    cfg["vlm"]["use_mock"] = True
    cfg["vlm"]["model"] = "mock"

    proj = Project(PROJECT)
    proj.set_setting("mode", "character")
    proj.set_setting("preset", "medical_strict")

    res = import_folder(proj, POOL)
    print(f"Import: {res.imported} Bilder, {res.errors} Fehler")

    t = Thresholds.from_config(
        {"quality": cfg["quality"], "near_duplicate": cfg["near_duplicate"]},
        "medical_strict",
    )
    compute_technical_features(proj, t)
    mark_exact_duplicates(proj)
    apply_decision_rules(proj, t)
    print("Vorsortierung: fertig")

    stats = run_vlm_rating(proj, cfg)
    print(f"Mock-Bewertung: {stats}")

    caps = run_caption_batch(
        proj, cfg,
        CaptionSettings(trigger="demo_char", profile="generic_nl_short",
                        length="kurz"),
    )
    print(f"Mock-Captions: {caps}")
    print(f"Demo-Projekt bereit: {PROJECT}")
    print("App starten (python app.py) und Projekt 'demo' laden.")
    return 0


if __name__ == "__main__":
    sys.exit(main())