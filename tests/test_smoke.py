"""Smoke-Test für Meilenstein 1: Import-Pipeline.

Ausführen mit:  python tests/test_smoke.py
Legt Testbilder in ein temporäres Verzeichnis, importiert sie doppelt
(Resume-Test) und prüft DB-Einträge, Thumbnails und Fehlerabfang.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_DIR))

import random  # noqa: E402

from PIL import Image, ImageDraw, ImageFilter  # noqa: E402

from core.importer import import_folder  # noqa: E402
from core.project import Project  # noqa: E402


def make_pool(src: Path) -> None:
    src.mkdir(parents=True, exist_ok=True)
    random.seed(42)
    for i in range(6):
        img = Image.new("RGB", (800, 600))
        d = ImageDraw.Draw(img)
        d.rectangle(
            [50 * i, 50, 200 + 50 * i, 500],
            fill=(random.randint(0, 255), random.randint(0, 255),
                  random.randint(0, 255)),
        )
        d.ellipse([100, 150, 400, 450], fill=(random.randint(0, 255), 128, 64))
        img.save(src / f"foto_{i}.jpg")
    shutil.copy(src / "foto_0.jpg", src / "foto_0_kopie.jpg")  # Duplikat
    Image.open(src / "foto_1.jpg").filter(
        ImageFilter.GaussianBlur(6)
    ).save(src / "unscharf.jpg")
    Image.open(src / "foto_2.jpg").resize((200, 150)).save(src / "klein.png")
    (src / "kaputt.jpg").write_bytes(b"not an image at all")  # defekt


def main() -> int:
    test = Path(tempfile.mkdtemp(prefix="ldg_test_"))
    try:
        src = test / "pool"
        make_pool(src)
        proj = Project(test / "proj")
        res = import_folder(proj, src)
        print(f"Lauf 1: importiert={res.imported} "
              f"übersprungen={res.skipped} fehler={res.errors}")
        assert res.imported == 9, res.imported  # 6 + Duplikat + 2 + kaputt?
        # kaputt.jpg erzeugt einen Fehler-Eintrag ohne import-Erfolg
        assert res.errors == 1, res.error_samples
        rows = proj.query_images()
        for r in rows:
            print("  -", Path(r["path"]).name,
                  (r["sha256"] or "")[:8],
                  f"{r['width']}x{r['height']}",
                  r["status"],
                  "FEHLER" if r["import_error"] else "")
        thumbs = list((test / "proj" / "cache" / "thumbs").glob("*.jpg"))
        print(f"Thumbnails: {len(thumbs)}")
        # 9 Bilder, aber das exakte Duplikat teilt sich das Thumbnail
        # (Dateiname basiert auf dem SHA-256) -> 8 eindeutige Thumbnails
        assert len(thumbs) == 8
        # Resume: zweiter Lauf importiert nichts Neues
        res2 = import_folder(proj, src)
        print(f"Lauf 2: importiert={res2.imported} "
              f"übersprungen={res2.skipped} fehler={res2.errors}")
        assert res2.imported == 0
        assert res2.skipped == 9
        assert res2.errors == 1  # kaputte Datei scheitert erneut (erwartet)
        print("SMOKE-TEST OK")
        return 0
    finally:
        shutil.rmtree(test, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())