"""Test für Meilenstein 5: Sichtungs-Logik (core/review.py).

Deckt ab: Filter/Sortierung, Batch-Aktionen, Vertreter-Tausch,
Badge-Thumbnails, Coverage-Statistik, Override-Persistenz.

Ausführen:  python tests/test_review.py
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_DIR))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from core import review  # noqa: E402
from core.importer import import_folder  # noqa: E402
from core.presort import Thresholds, apply_decision_rules, \
    compute_technical_features  # noqa: E402
from core.project import Project  # noqa: E402
from core.rating import run_vlm_rating  # noqa: E402


def _img(w: int, h: int, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8))


def main() -> int:
    testdir = Path(tempfile.mkdtemp(prefix="ldg_review_"))
    try:
        src = testdir / "pool"
        src.mkdir()
        names = ["a1", "a2", "a3", "b1", "unscharf_b1", "klein_b1",
                 "narbe_b1"]
        for i, n in enumerate(names):
            _img(600, 500, 30 + i).save(src / f"{n}.jpg", quality=95)
        proj = Project(testdir / "proj")
        proj.set_setting("mode", "character")
        res = import_folder(proj, src)
        assert res.imported == 7

        cfg_q = {"quality": {"min_side_px": 400, "sharpness_threshold": 50,
                             "sharpness_ref_side": 1024, "exposure_min": 5,
                             "exposure_max": 250, "contrast_min": 5},
                 "near_duplicate": {"hamming_threshold": 6}}
        t = Thresholds.from_config(cfg_q)
        compute_technical_features(proj, t)
        apply_decision_rules(proj, t)
        cfg = {"vlm": {"use_mock": True, "model": "mock",
                       "max_retries": 1, "parallel_requests": 2,
                       "image_max_side": 512}}
        run_vlm_rating(proj, cfg)

        rows = {Path(r["path"]).name: r for r in proj.query_images()}
        assert rows["unscharf_b1.jpg"]["status"] == "auto_reject"

        # ---- Filter ----
        rejects = review.filter_images(proj, statuses=["auto_reject"])
        assert all(r["status"] == "auto_reject" for r in rejects)
        assert len(rejects) >= 1

        keeps = review.filter_images(proj, statuses=["auto_keep"])
        assert len(keeps) >= 3

        found = review.filter_images(proj, search="unscharf")
        assert len(found) == 1 and "unscharf" in found[0]["path"]

        by_score = review.filter_images(proj, sort="score")
        assert len(by_score) == 7  # alle haben vlm_json (Mock)

        # ---- Badge-Thumbnails ----
        for r in proj.query_images(limit=3):
            thumb = review.make_badge_thumb(proj, r)
            assert thumb and Path(thumb).exists(), thumb

        # ---- Batch-Aktionen ----
        keep_ids = [r["id"] for r in keeps]
        n = review.batch_override(proj, keep_ids, "keep")
        assert n == len(keep_ids)
        manual_kept = review.filter_images(proj, statuses=["manual_keep"])
        assert len(manual_kept) == len(keep_ids)

        # Zurück auf auto
        review.batch_override(proj, keep_ids[:1], None)
        assert len(review.filter_images(proj, statuses=["manual_keep"])) \
            == len(keep_ids) - 1

        # auto_reject bestätigen
        confirmed = review.confirm_auto_rejects(proj)
        assert confirmed >= 1
        assert review.filter_images(
            proj, statuses=["auto_reject"],
        ) and all(r["manual_override"] == "reject"
                  for r in review.filter_images(proj, statuses=["auto_reject"]))

        # ---- Vertreter-Tausch (Cluster simulieren) ----
        a_ids = [rows["a1.jpg"]["id"], rows["a2.jpg"]["id"],
                 rows["a3.jpg"]["id"]]
        for i, aid in enumerate(a_ids):
            proj.update_image(aid, cluster_id=99)
        review.swap_representative(proj, 99, a_ids[1])
        rep = proj.conn.execute(
            "SELECT manual_override FROM images WHERE id = ?",
            (a_ids[1],),
        ).fetchone()
        assert rep["manual_override"] == "keep"
        other = proj.conn.execute(
            "SELECT reason_code FROM images WHERE id = ?",
            (a_ids[0],),
        ).fetchone()
        assert other["reason_code"] == "redundant"

        # ---- Coverage-Statistik ----
        stats = review.coverage_stats(proj)
        assert "behalten" in stats
        assert "Körperteil-Abdeckung" in stats or "Winkel" in stats

        # ---- Override überlebt (DB persistiert) ----
        reloaded = Project(testdir / "proj")
        row = reloaded.conn.execute(
            "SELECT manual_override FROM images WHERE id = ?",
            (a_ids[1],),
        ).fetchone()
        assert row["manual_override"] == "keep"

        # ---- Crop ----
        crop = review.make_center_crop(reloaded,
                                       reloaded.query_images(limit=1)[0])
        assert crop and Path(crop).exists()

        print("REVIEW-TEST OK")
        return 0
    finally:
        shutil.rmtree(testdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())