"""Test für Meilenstein 3: Clustering (ohne echtes Modell).

Die Embeddings werden synthetisch in die DB geschrieben, damit die
Clustering-Logik unabhängig vom Model-Download testbar ist:

- zwei Cluster mit je 3 ähnlichen Bildern
- Vertreter = schärfstes Bild bleibt, Rest wird 'redundant'
- manual_override überlebt das Markieren
- keep_per_cluster = 2 behält zwei pro Cluster

Ausführen:  python tests/test_clustering.py
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_DIR))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from core.clustering import build_clusters, quality_score  # noqa: E402
from core.importer import import_folder  # noqa: E402
from core.project import Project  # noqa: E402


def _img(w: int, h: int, seed: int, color: tuple) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    img = Image.fromarray(arr)
    ImageDraw.Draw(img).rectangle([10, 10, w // 2, h // 2], fill=color)
    return img


def _unit(vec: np.ndarray) -> bytes:
    v = vec / np.linalg.norm(vec)
    return v.astype(np.float32).tobytes()


def main() -> int:
    testdir = Path(tempfile.mkdtemp(prefix="ldg_cluster_"))
    try:
        src = testdir / "pool"
        src.mkdir()
        # 6 Bilder: A1..A3 ähnlich (Cluster A), B1..B3 ähnlich (Cluster B)
        for i in range(3):
            _img(600, 500, 10 + i, (200, 30, 30)).save(src / f"A{i + 1}.jpg",
                                                        quality=95)
        for i in range(3):
            _img(600, 500, 50 + i, (30, 30, 200)).save(src / f"B{i + 1}.jpg",
                                                        quality=95)
        proj = Project(testdir / "proj")
        res = import_folder(proj, src)
        assert res.imported == 6 and res.errors == 0

        # Synthetische Embeddings: A geteilt eine Richtung, B eine andere
        dim = 64
        rng = np.random.default_rng(7)
        vec_a = rng.normal(size=dim)
        vec_b = rng.normal(size=dim)
        rows = {Path(r["path"]).name: r for r in proj.query_images()}
        for name, row in rows.items():
            base = vec_a if name.startswith("A") else vec_b
            noise = rng.normal(scale=0.01, size=dim)
            proj.update_image(row["id"], embedding=_unit(base + noise))
            # Schärfe unterscheidbar machen: A2 ist am schärfsten
            proj.update_image(row["id"], sharpness=100.0, min_side=600)
        proj.update_image(rows["A2.jpg"]["id"], sharpness=400.0)
        proj.update_image(rows["B3.jpg"]["id"], sharpness=450.0)

        cfg = {
            "clustering": {"enabled": True, "similarity_threshold": 0.90,
                           "keep_per_cluster": 1},
            "near_duplicate": {"hamming_threshold": 6},
        }
        stats = build_clusters(proj, cfg)
        assert stats["clusters"] == 2, stats
        assert stats["redundant"] == 4, stats  # 2 pro Cluster

        rows2 = {Path(r["path"]).name: r for r in proj.query_images()}
        # Vertreter: A2 und B3 (höchste Schärfe)
        assert rows2["A2.jpg"]["cluster_id"] is not None
        assert rows2["A2.jpg"]["reason_code"] != "redundant"
        for n in ("A1.jpg", "A3.jpg"):
            assert rows2[n]["reason_code"] == "redundant"
            assert rows2[n]["status"] == "auto_reject"
        for n in ("B1.jpg", "B2.jpg"):
            assert rows2[n]["reason_code"] == "redundant"
        assert rows2["B3.jpg"]["reason_code"] != "redundant"
        # Cluster-IDs unterschiedlich für A und B
        assert rows2["A1.jpg"]["cluster_id"] != rows2["B1.jpg"]["cluster_id"]

        # Manual Override überlebt: A1 manuell behalten -> wird nicht
        # mehr als redundant markiert (Status bleibt, aber Grund darf
        # beim Neubuild nicht überschrieben werden)
        proj.update_image(rows2["A1.jpg"]["id"], manual_override="keep")
        # Cluster-Zuordnungen zurücksetzen für zweiten Lauf
        proj.conn.execute("UPDATE images SET cluster_id = NULL, "
                          "status = 'new', reason_code = NULL")
        proj.commit()
        stats2 = build_clusters(proj, cfg)
        rows3 = {Path(r["path"]).name: r for r in proj.query_images()}
        assert rows3["A1.jpg"]["manual_override"] == "keep"
        assert rows3["A1.jpg"]["reason_code"] != "redundant", \
            "manual_override darf nicht überschrieben werden"

        # keep_per_cluster = 2 -> nur noch 2 redundant
        proj.conn.execute("UPDATE images SET cluster_id = NULL, "
                          "status = 'new', reason_code = NULL, "
                          "manual_override = NULL")
        proj.commit()
        proj.set_setting("keep_per_cluster", 2)
        stats3 = build_clusters(proj, cfg)
        assert stats3["redundant"] == 2, stats3

        # quality_score-Skala plausibel
        assert 0.0 <= quality_score(None, None) <= 1.0
        assert quality_score(400, 800, 9.0) > quality_score(50, 300, 2.0)

        print("CLUSTERING-TEST OK")
        return 0
    finally:
        shutil.rmtree(testdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())