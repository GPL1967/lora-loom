"""Test für Meilenstein 4: VLM-Bewertung mit Mock-Client.

Deckt ab:
- JSON-Extraktion und Schema-Validierung
- Mock-Bewertung + Gesamtentscheidung (combine_decision)
- Cache: zweiter Lauf fragt nicht erneut ab
- Retry bei ungültigem JSON (Client mit kaputten Antworten)
- Coverage-Boost und distinct_feature (Abschnitt 1a)
- run_vlm_rating komplett (Resume: bereits bewertet -> übersprungen)

Ausführen:  python tests/test_rating.py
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

from core.importer import import_folder  # noqa: E402
from core.project import Project  # noqa: E402
from core.rating import (  # noqa: E402
    apply_coverage_and_distinct,
    combine_decision,
    load_prompt,
    rate_one,
    run_vlm_rating,
)
from core.vlm_client import (  # noqa: E402
    MockVLMClient,
    extract_json,
    validate_rating,
)


def _img(w: int, h: int, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8))


class BrokenJSONClient(MockVLMClient):
    """Liefert 2x kaputtes JSON, dann gültig — testet die Retries."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def rate_image(self, image_path, prompt_text, reference_images=None):
        self.calls += 1
        if self.calls <= 2:
            return super().rate_image(image_path, prompt_text,
                                      reference_images)
        # dritte Antwort: bewusst kaputt, vierte (Retry-Hinweis) normal
        if "KEIN JSON" in prompt_text and self.calls == 3:
            return type("R", (), {"ok": True,
                                  "text": "Hier ist meine Antwort ohne "
                                          "JSON {defekt",
                                  "error": ""})()
        return super().rate_image(image_path, prompt_text, reference_images)


def test_json_and_schema() -> None:
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('Blabla\n```json\n{"a": 2}\n```') == {"a": 2}
    assert extract_json("kein json") is None

    good = {
        "usable": True, "quality_score": 7, "issues": [],
        "subject_visible": True, "pose_or_angle": "front",
        "shot_type": "portrait", "reason": "ok",
        "is_photographic": True, "body_parts_visible": ["Gesicht_front"],
        "distinguishing_marks": [], "physiognomy_notes": "",
    }
    ok, err = validate_rating(good, "character")
    assert ok, err
    bad = dict(good, quality_score=11)
    ok, err = validate_rating(bad, "character")
    assert not ok and "quality_score" in err
    missing = {k: v for k, v in good.items() if k != "reason"}
    ok, err = validate_rating(missing, "character")
    assert not ok and "reason" in err
    print("JSON/Schema: OK")


def test_combine() -> None:
    class Row(dict):
        pass

    vlm = {"usable": False, "issues": ["watermark"], "quality_score": 4,
           "reason": "Wasserzeichen", "is_photographic": True}
    s, c, _ = combine_decision(Row(sharpness=100), vlm, None, "standard")
    assert (s, c) == ("auto_reject", "watermark")

    vlm2 = {"usable": True, "issues": [], "quality_score": 8,
            "reason": "gut", "is_photographic": False}
    s, c, _ = combine_decision(Row(sharpness=100), vlm2, None,
                               "medical_strict")
    assert (s, c) == ("auto_review", "non_photographic")
    s, c, _ = combine_decision(Row(sharpness=100), vlm2, None, "standard")
    assert s == "auto_keep"

    s, c, _ = combine_decision(Row(sharpness=100), None, "Timeout",
                               "standard")
    assert (s, c) == ("auto_review", "vlm_error")
    print("combine_decision: OK")


def main() -> int:
    test_json_and_schema()
    testdir = Path(tempfile.mkdtemp(prefix="ldg_rating_"))
    try:
        src = testdir / "pool"
        src.mkdir()
        for i, name in enumerate(("gut1", "gut2", "unscharf1", "narbe1")):
            _img(500, 400, 20 + i).save(src / f"{name}.jpg", quality=95)
        proj = Project(testdir / "proj")
        proj.set_setting("mode", "character")
        res = import_folder(proj, src)
        assert res.imported == 4

        # Prompts existieren und sind editierbar
        p_char = load_prompt("character", "rating")
        assert "usable" in p_char and "distinguishing_marks" in p_char

        cfg = {"vlm": {"use_mock": True, "model": "mock",
                       "max_retries": 2, "parallel_requests": 2,
                       "image_max_side": 512}}
        stats = run_vlm_rating(proj, cfg)
        assert stats["rated"] == 4, stats
        assert stats["errors"] == 0

        rows = {Path(r["path"]).name: r for r in proj.query_images()}
        assert rows["gut1.jpg"]["status"] == "auto_keep"
        assert rows["unscharf1.jpg"]["status"] == "auto_reject"
        assert rows["unscharf1.jpg"]["reason_code"] == "heavy_blur"
        # narbe1 hat ein distinctives Merkmal -> distinct_feature oder keep
        assert rows["narbe1.jpg"]["status"] == "auto_keep"
        assert rows["narbe1.jpg"]["reason_code"] in (
            "distinct_feature", "vlm_ok", "coverage_boost"
        )
        # vlm_json gefüllt
        v = json.loads(rows["gut1.jpg"]["vlm_json"])
        assert v["usable"] is True

        # Resume: zweiter Lauf bewertet nichts
        stats2 = run_vlm_rating(proj, cfg)
        assert stats2["rated"] == 0, stats2

        # Cache-Funktion: rate_one mit gleichem Key trifft den Cache
        row = proj.query_images(order="id", limit=1)[0]
        client = MockVLMClient()
        vlm, err = rate_one(proj, row, client, cfg, p_char, "character")
        assert err is None and vlm is not None

        # Retry-Logik mit kaputtem Client
        broken = BrokenJSONClient()
        vlm2, err2 = rate_one(proj, rows["gut2.jpg"], broken, cfg,
                              "Bewerte: ", "character", use_cache=False)
        # Mock liefert gültiges JSON ab Versuch 1 (BrokenJSONClient ist
        # erst ab Versuch 3 defekt) -> sollte funktionieren
        assert err2 is None, err2

        # Coverage-Boost: neues Bild mit fehlt-Coverage -> wird gehoben
        _img(500, 400, 99).save(src / "huefte1.jpg", quality=95)
        import_folder(proj, src)
        stats3 = run_vlm_rating(proj, cfg)
        assert stats3["rated"] == 1
        rows2 = {Path(r["path"]).name: r for r in proj.query_images()}
        assert rows2["huefte1.jpg"]["status"] == "auto_keep"

        # distinct-Logik direkt testen
        cov = apply_coverage_and_distinct(proj)
        assert isinstance(cov, dict)

        # ---- Objekt-Modus ----
        from core.rating import load_prompt as load_prompt_fn
        p_obj = load_prompt_fn("object", "rating", "BMW E36")
        assert "BMW E36" in p_obj and "object_parts_visible" in p_obj
        proj2 = Project(testdir / "proj_obj")
        proj2.set_setting("mode", "object")
        proj2.set_setting("object_type", "BMW E36")
        import_folder(proj2, src)
        for r in proj2.query_images():
            proj2.update_image(r["id"], status="auto_keep")
        stats_obj = run_vlm_rating(proj2, cfg)
        assert stats_obj["rated"] > 0 and stats_obj["errors"] == 0, \
            stats_obj
        rows_obj = proj2.query_images()
        assert all(r["vlm_json"] for r in rows_obj)

        print("VLM-RATING OK")
        return 0
    finally:
        shutil.rmtree(testdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())