"""Test für Meilenstein 6: Captioning.

Deckt ab: Profil-Loading, Prompt-Kombination (Modus × Profil),
Triggerwort-Validierung, Nachbearbeitung (Position, Duplikate,
Verbotsliste), Preview + Batch mit Mock-Client, Resume.

Ausführen:  python tests/test_captioning.py
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_DIR))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from core.captioning import (  # noqa: E402
    CaptionSettings,
    build_caption_prompt,
    generate_caption,
    kept_images,
    load_profiles,
    postprocess_caption,
    preview_captions,
    run_caption_batch,
    validate_trigger,
)
from core.importer import import_folder  # noqa: E402
from core.project import Project  # noqa: E402
from core.rating import run_vlm_rating  # noqa: E402


def _img(w: int, h: int, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8))


def test_profiles() -> None:
    profiles = load_profiles()
    for expected in ("krea2", "moss_image", "minimax_h3_image",
                     "generic_nl_short", "generic_nl_long", "generic_tags"):
        assert expected in profiles, f"Profil fehlt: {expected}"
    assert profiles["moss_image"]["export"]["separator"] == "---===---"
    assert profiles["minimax_h3_image"]["export"]["target_side"] == 0
    print("Profile: OK")


def test_trigger_validation() -> None:
    assert validate_trigger("ohwx_char") == []
    assert any("Leerzeichen" in w for w in validate_trigger("mein char"))
    assert any("gängige" in w for w in validate_trigger("person"))
    assert validate_trigger("") == ["Triggerwort ist leer."]
    print("Trigger-Validierung: OK")


def test_postprocess() -> None:
    s = CaptionSettings(trigger="ohwx_char", position="anfang")
    # Trigger fehlt -> wird vorangestellt
    cap, warns = postprocess_caption("a man in a red jacket", s)
    assert cap.startswith("ohwx_char")
    assert any("Triggerwort fehlt" in w for w in warns)
    # Trigger mitten in der Caption -> an den Anfang
    cap, warns = postprocess_caption(
        "a photo of ohwx_char standing", s)
    assert cap.startswith("ohwx_char")
    # Doppelte Tags entfernen
    cap, _ = postprocess_caption("a, man, a, red jacket", s)
    assert cap.count("a,") <= 1 or cap == "a, man, red jacket"
    # Markdown/Einleitung weg
    cap, _ = postprocess_caption("```ohwx_char, portrait```", s)
    assert cap.startswith("ohwx_char") and "```" not in cap
    # Verbotsliste
    s2 = CaptionSettings(trigger="sks", forbidden_words=["watermark"])
    cap, warns = postprocess_caption("sks, portrait, watermark text", s2)
    assert "watermark" not in cap.lower()
    assert any("Verbotsliste" in w for w in warns)
    print("Nachbearbeitung: OK")


def main() -> int:
    test_profiles()
    test_trigger_validation()
    test_postprocess()

    testdir = Path(tempfile.mkdtemp(prefix="ldg_caption_"))
    try:
        src = testdir / "pool"
        src.mkdir()
        for i in range(4):
            _img(500, 400, 60 + i).save(src / f"c{i}.jpg", quality=95)
        proj = Project(testdir / "proj")
        proj.set_setting("mode", "character")
        import_folder(proj, src)
        # alles als behalten markieren (ohne technische Bewertung)
        for r in proj.query_images():
            proj.update_image(r["id"], status="auto_keep")
        assert len(kept_images(proj)) == 4

        cfg = {"vlm": {"use_mock": True, "model": "mock",
                       "max_retries": 1, "parallel_requests": 1,
                       "image_max_side": 512}}
        settings = CaptionSettings(trigger="ohwx_char",
                                   profile="krea2", length="kurz")

        # Prompt-Kombination enthält Modus-Regeln + Profil + Trigger
        profiles = load_profiles()
        prompt = build_caption_prompt("character", profiles["krea2"],
                                      settings)
        assert "ohwx_char" in prompt
        assert "variabel" in prompt  # aus caption_character.md
        assert "Krea 2" in prompt    # Profil-Block

        # Preview an Beispielen (Mock liefert JSON-Antwort; Caption-Post-
        # processing greift trotzdem)
        previews = preview_captions(proj, cfg, settings, count=3)
        assert len(previews) == 3
        for path, caption, warns in previews:
            assert isinstance(caption, str)

        # Batch
        stats = run_caption_batch(proj, cfg, settings)
        assert stats["captioned"] == 4, stats
        caps = proj.get_captions()
        assert len(caps) == 4

        # Resume: zweiter Lauf captionet nichts
        stats2 = run_caption_batch(proj, cfg, settings)
        assert stats2["captioned"] == 0, stats2

        # Manuell editierte Captions bleiben beim Resume erhalten
        first_id = list(caps.keys())[0]
        proj.conn.execute(
            "UPDATE captions SET manual_edit = 1 WHERE image_id = ?",
            (first_id,))
        proj.commit()
        stats3 = run_caption_batch(proj, cfg, settings)
        assert stats3["captioned"] == 0, stats3
        # Mit force=True werden alle neu generiert
        stats4 = run_caption_batch(proj, cfg, settings, force=True)
        assert stats4["captioned"] == 4, stats4

        # Stil-Modus-Prompt nennt Stilverbot
        proj.set_setting("mode", "style")
        prompt_style = build_caption_prompt("style", profiles["krea2"],
                                            settings)
        assert "Stil selbst nicht" in prompt_style

        # Objekt-Modus-Prompt enthält Objekt-Typ + Triggerwort
        prompt_obj = build_caption_prompt("object", profiles["krea2"],
                                          settings,
                                          object_type="BMW E36")
        assert "BMW E36" in prompt_obj
        assert "ohwx_char" in prompt_obj
        assert "{object_type}" not in prompt_obj

        print("CAPTIONING-TEST OK")
        return 0
    finally:
        shutil.rmtree(testdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())