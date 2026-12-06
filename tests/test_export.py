"""Test für Meilenstein 7: Export.

Deckt ab: Bild/.txt-Paare, Skalierung, Umbenennung, Kohya-Struktur,
Manifest-Inhalt, Überspringen caption-loser Bilder, Nicht-Destruktivität
(Originale unverändert).

Ausführen:  python tests/test_export.py
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_DIR))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from core.captioning import CaptionSettings, run_caption_batch  # noqa: E402
from core.export import ExportOptions, export_dataset  # noqa: E402
from core.importer import import_folder  # noqa: E402
from core.project import Project  # noqa: E402


def _img(w: int, h: int, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8))


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    testdir = Path(tempfile.mkdtemp(prefix="ldg_export_"))
    try:
        src = testdir / "pool"
        src.mkdir()
        for i in range(5):
            _img(800, 600, 70 + i).save(src / f"e{i}.jpg", quality=95)
        proj = Project(testdir / "proj")
        proj.set_setting("mode", "character")
        import_folder(proj, src)
        rows = proj.query_images()
        # 4 behalten, 1 verwerfen
        for i, r in enumerate(rows):
            proj.update_image(r["id"],
                              status="auto_reject" if i == 4 else "auto_keep")
        hashes_before = {Path(r["path"]).name: _sha(Path(r["path"]))
                         for r in rows}

        cfg = {"vlm": {"use_mock": True, "model": "mock",
                       "max_retries": 1, "parallel_requests": 1,
                       "image_max_side": 512}}
        settings = CaptionSettings(trigger="ohwx_char", profile="krea2")
        stats = run_caption_batch(proj, cfg, settings)
        assert stats["captioned"] == 4, stats

        # Export: skalieren + Nummerierung + Kohya-Ordner
        opts = ExportOptions(
            target_dir=str(testdir / "out"),
            scale_mode="laengste_kante", target_side=400,
            rename_mode="nummer",
            kohya_folder=True, kohya_repeats=3,
        )
        result = export_dataset(proj, cfg, settings, opts)
        assert result["exported"] == 4, result
        assert result["errors"] == 0

        kohya_dir = Path(result["target"])
        assert kohya_dir.name == "3_ohwx_char", kohya_dir.name
        files = sorted(p.name for p in kohya_dir.iterdir())
        txts = [f for f in files if f.endswith(".txt")]
        imgs = [f for f in files if f.endswith(".jpg")]
        assert len(txts) == 4 and len(imgs) == 4, files
        assert "dataset_manifest.json" in files

        # Skalierung geprüft
        with Image.open(kohya_dir / "0001.jpg") as im:
            assert max(im.size) == 400, im.size

        # Manifest-Inhalt
        manifest = json.loads(
            (kohya_dir / "dataset_manifest.json").read_text(
                encoding="utf-8"))
        assert manifest["image_count"] == 4
        assert manifest["trigger_word"] == "ohwx_char"
        assert manifest["profile"] == "krea2"
        assert len(manifest["images"]) == 4
        entry = manifest["images"][0]
        assert entry["sha256"] and entry["caption"]
        assert "sharpness" in entry["metrics"]

        # Originale unverändert
        for name, sha in hashes_before.items():
            assert _sha(src / name) == sha, f"{name} wurde verändert!"

        # Caption-loser Export wird übersprungen (nicht mitgenommen)
        opts2 = ExportOptions(target_dir=str(testdir / "out2"),
                              include_without_caption=False)
        # Eine Caption entfernen
        caps = proj.get_captions()
        first = list(caps.keys())[0]
        proj.conn.execute("UPDATE captions SET text = '' WHERE image_id = ?",
                          (first,))
        proj.commit()
        result2 = export_dataset(proj, cfg, settings, opts2)
        assert result2["exported"] == 3, result2
        assert result2["skipped_no_caption"] == 1, result2

        print("EXPORT-TEST OK")
        return 0
    finally:
        shutil.rmtree(testdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())