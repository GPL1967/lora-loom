"""Skalierungstest (Abnahmekriterium): ~200 gemischte Bilder inkl.
absichtlicher Duplikate, unscharfer und kleiner Bilder werden
importiert und vorsortiert — Laufzeit im Rahmen, Fehler abgefangen.

Ausführen:  python tests\test_scale.py
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import time
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_DIR))

import numpy as np  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402

from core.importer import import_folder  # noqa: E402
from core.presort import Thresholds, apply_decision_rules, \
    compute_technical_features  # noqa: E402
from core.project import Project  # noqa: E402
from core.rating import run_vlm_rating  # noqa: E402


def main() -> int:
    testdir = Path(tempfile.mkdtemp(prefix="ldg_scale_"))
    try:
        src = testdir / "pool"
        src.mkdir()
        rng = np.random.default_rng(11)
        t0 = time.time()
        n = 200
        for i in range(n):
            arr = rng.integers(30, 230, (640, 480, 3), dtype=np.uint8)
            img = Image.fromarray(arr)
            img.save(src / f"img_{i:03d}.jpg", quality=92)
        # absichtliche Störungen
        for i in range(10):  # exakte Duplikate
            shutil.copy(src / f"img_{i:03d}.jpg",
                        src / f"dup_{i:03d}.jpg")
        for i in range(10):  # unscharf
            Image.open(src / f"img_{100 + i:03d}.jpg").filter(
                ImageFilter.GaussianBlur(8)).save(
                src / f"blur_{i:03d}.jpg", quality=92)
        for i in range(10):  # klein
            Image.open(src / f"img_{150 + i:03d}.jpg").resize(
                (180, 140)).save(src / f"small_{i:03d}.png")
        (src / "kaputt.jpg").write_bytes(b"xxx")  # defekt
        print(f"Bilder erzeugt in {time.time() - t0:.1f}s "
              f"({len(list(src.iterdir()))} Dateien)")

        proj = Project(testdir / "proj")
        t0 = time.time()
        res = import_folder(proj, src)
        t_import = time.time() - t0
        print(f"Import: {res.imported} neu, {res.skipped} übersprungen, "
              f"{res.errors} Fehler in {t_import:.1f}s")
        # 200 + 10 Duplikate + 10 unscharf + 10 klein = 230 gültig
        assert res.imported == 230 and res.errors == 1

        cfg = {"quality": {"min_side_px": 300, "sharpness_threshold": 60,
                           "sharpness_ref_side": 1024, "exposure_min": 10,
                           "exposure_max": 245, "contrast_min": 8},
               "near_duplicate": {"hamming_threshold": 6},
               "vlm": {"use_mock": True, "model": "mock",
                       "max_retries": 1, "parallel_requests": 2,
                       "image_max_side": 512},
               "clustering": {"enabled": False}}
        t = Thresholds.from_config({
            "quality": cfg["quality"],
            "near_duplicate": cfg["near_duplicate"],
        })
        t0 = time.time()
        meas = compute_technical_features(proj, t)
        print(f"Messung: {meas} in {time.time() - t0:.1f}s")
        assert meas["measured"] + meas["errors"] >= 220

        from core.dedupe import mark_exact_duplicates  # noqa: E402
        dup_stats = mark_exact_duplicates(proj)
        dec = apply_decision_rules(proj, t)
        print(f"Duplikate: {dup_stats}; Regeln: {dec}")

        t0 = time.time()
        stats = run_vlm_rating(proj, cfg)
        print(f"VLM-Bewertung (Mock): {stats} in "
              f"{time.time() - t0:.1f}s")

        # Ergebnisse plausibel: Duplikate + Unscharfes + Kleine marked
        rejects = proj.count_images("WHERE status = 'auto_reject'")
        dups = proj.count_images("WHERE reason_code = 'duplicate'")
        lowres = proj.count_images("WHERE reason_code = 'low_resolution'")
        blurry = proj.count_images(
            "WHERE reason_code IN ('subject_blur', 'heavy_blur')")
        print(f"auto_reject: {rejects} (davon duplicate: {dups}, "
              f"low_resolution: {lowres}, blur: {blurry})")
        assert dups >= 10, "Duplikate müssen erkannt werden"
        assert lowres >= 10, "Kleine Bilder müssen markiert werden"
        assert blurry >= 10, "Unscharfe Bilder müssen markiert werden"

        # Resume: zweiter Messlauf ist ein No-Op
        meas2 = compute_technical_features(proj, t)
        assert meas2["measured"] == 0, meas2

        print("SCALE-TEST OK")
        return 0
    finally:
        shutil.rmtree(testdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())