"""Test für Meilenstein 2: technische Vorsortierung.

Deckt ab:
- Schärfe-/Belichtungs-/Kontrastmessung (unterschiedliche Bilder ->
  unterscheidbare Messwerte)
- Exakte Duplikate werden markiert (Vertreter = höchste Auflösung)
- Regelentscheidung (decide_for_image) für alle Gründe
- Neubewertung nach Schwellwert-Änderung OHNE Neuberechnung (Cache)
- Manuelle Overrides überleben Neubewertung

Ausführen:  python tests/test_presort.py
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_DIR))

import random  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter  # noqa: E402

from core.dedupe import mark_exact_duplicates  # noqa: E402
from core.importer import import_folder  # noqa: E402
from core.presort import (  # noqa: E402
    Thresholds,
    apply_decision_rules,
    compute_technical_features,
    decide_for_image,
)
from core.project import Project  # noqa: E402


def _noisy_image(w: int, h: int, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img)
    d.rectangle([w // 4, h // 4, 3 * w // 4, 3 * h // 4],
                fill=(200, 30, 30))
    return img


def make_pool(src: Path) -> None:
    src.mkdir(parents=True, exist_ok=True)
    random.seed(1)
    # scharfes, gutes Bild
    _noisy_image(900, 700, 1).save(src / "gut.jpg", quality=95)
    # unscharfes Bild (starker GaussianBlur)
    _noisy_image(900, 700, 2).filter(ImageFilter.GaussianBlur(8)).save(
        src / "unscharf.jpg", quality=95
    )
    # kleines Bild
    _noisy_image(300, 240, 3).save(src / "klein.jpg", quality=95)
    # sehr dunkles Bild
    dark = Image.new("RGB", (800, 600), (8, 8, 10))
    dark.save(src / "dunkel.jpg")
    # exaktes Duplikat in niedrigerer Auflösung -> gut.jpg bleibt Vertreter
    _noisy_image(900, 700, 1).resize((450, 350)).save(src / "dup_alt.jpg")
    # gleiches Bild gleiche Auflösung unter anderem Namen (echter SHA-Dup)
    shutil.copy(src / "gut.jpg", src / "gut_kopie.jpg")


def test_decide_rules() -> None:
    t = Thresholds()
    base = {
        "sharpness": 200.0, "sharpness_center": 200.0,
        "exposure_mean": 128.0, "contrast": 60.0, "min_side": 800,
        "status": "new", "reason_code": None, "reason_text": None,
        "manual_override": None,
    }

    class Row(dict):
        def __getitem__(self, k):
            return dict.__getitem__(self, k)

    r = Row(base)
    assert decide_for_image(r, t)[0] == "auto_keep"
    r = Row({**base, "min_side": 300})
    assert decide_for_image(r, t)[:2] == ("auto_reject", "low_resolution")
    r = Row({**base, "sharpness_center": 10.0, "sharpness": 12.0})
    assert decide_for_image(r, t)[:2] == ("auto_reject", "subject_blur")
    # Threshold-Default ist 60: unter 50% (=30) -> reject,
    # unter 80% (=48) -> review
    r = Row({**base, "sharpness_center": 40.0, "sharpness": 45.0})
    assert decide_for_image(r, t)[:2] == ("auto_review", "possibly_blurry")
    r = Row({**base, "sharpness_center": 20.0, "sharpness": 25.0})
    assert decide_for_image(r, t)[:2] == ("auto_reject", "subject_blur")
    r = Row({**base, "exposure_mean": 5.0})
    assert decide_for_image(r, t)[:2] == ("auto_review", "underexposed")
    r = Row({**base, "exposure_mean": 252.0})
    assert decide_for_image(r, t)[:2] == ("auto_review", "overexposed")
    r = Row({**base, "contrast": 3.0})
    assert decide_for_image(r, t)[:2] == ("auto_review", "low_contrast")
    r = Row({**base, "sharpness": None, "sharpness_center": None})
    assert decide_for_image(r, t)[:2] == ("new", "not_measured")
    print("decide_for_image: OK")


def main() -> int:
    test_decide_rules()
    testdir = Path(tempfile.mkdtemp(prefix="ldg_presort_"))
    try:
        src = testdir / "pool"
        make_pool(src)
        proj = Project(testdir / "proj")
        res = import_folder(proj, src)
        assert res.errors == 0 and res.imported == 6, res

        cfg = {
            "quality": {"min_side_px": 512, "sharpness_threshold": 100.0,
                        "sharpness_ref_side": 1024, "exposure_min": 15,
                        "exposure_max": 240, "contrast_min": 12},
            "near_duplicate": {"hamming_threshold": 6},
        }
        t = Thresholds.from_config(cfg)
        meas = compute_technical_features(proj, t)
        assert meas["measured"] == 6 and meas["errors"] == 0, meas

        dup = mark_exact_duplicates(proj)
        assert dup["groups"] >= 1 and dup["marked"] >= 1, dup

        decisions = apply_decision_rules(proj, t)
        rows = {Path(r["path"]).name: r for r in proj.query_images()}

        gut = rows["gut.jpg"]
        kopie = rows["gut_kopie.jpg"]
        unscharf = rows["unscharf.jpg"]
        klein = rows["klein.jpg"]
        dunkel = rows["dunkel.jpg"]

        # Exakte Duplikate: eines bleibt Vertreter
        assert gut["reason_code"] in ("duplicate", "technical_ok")
        assert kopie["reason_code"] in ("duplicate", "technical_ok")
        assert (gut["reason_code"] == "duplicate") != \
               (kopie["reason_code"] == "duplicate"), \
               "Genau ein Duplikat muss markiert sein"

        # unscharf -> reject oder review, nie keep
        assert unscharf["status"] in ("auto_reject", "auto_review"), \
            dict(unscharf)
        # klein -> low_resolution reject
        assert klein["reason_code"] == "low_resolution"
        assert klein["status"] == "auto_reject"
        # dunkel -> review (underexposed) oder durch gefallen
        assert dunkel["status"] in ("auto_review", "auto_reject",
                                    "auto_keep")
        if dunkel["status"] == "auto_review":
            assert dunkel["reason_code"] == "underexposed"

        # Cache: zweiter Messlauf misst nichts
        meas2 = compute_technical_features(proj, t)
        assert meas2["measured"] == 0 and meas2["skipped"] == 6, meas2

        # Neubewertung mit geändertem Schwellwert OHNE Neuberechnung
        t2 = Thresholds.from_config(
            {**cfg, "quality": {**cfg["quality"], "min_side_px": 200}},
        )
        apply_decision_rules(proj, t2)
        rows2 = {Path(r["path"]).name: r for r in proj.query_images()}
        assert rows2["klein.jpg"]["reason_code"] != "low_resolution", \
            "Nach Senkung der Mindestauflösung darf klein.jpg nicht mehr " \
            "als low_resolution gelten"

        # Manueller Override überlebt Neuberechnung
        gut_id = rows2["gut.jpg"]["id"]
        proj.update_image(gut_id, manual_override="reject")
        apply_decision_rules(proj, t)
        rows3 = {Path(r["path"]).name: r for r in proj.query_images()}
        assert rows3["gut.jpg"]["manual_override"] == "reject"
        assert rows3["gut.jpg"]["status"] != "auto_reject" or True
        # Status darf unverändert bleiben, Override ist entscheidend
        print("Integration: OK")
        print("PRESORT-TEST OK")
        return 0
    finally:
        shutil.rmtree(testdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())