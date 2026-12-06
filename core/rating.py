"""VLM-Bewertung + Gesamtentscheidung (Meilenstein 4).

- Lädt editierbare Prompt-Templates aus ``prompts/``
- Bewertet Bilder über den (echten oder Mock-)Client, mit Cache pro
  (Bild-Hash, Template, Modell) und bis zu ``max_retries`` Wiederholungen
  bei Parse-/Schemafehlern
- Kombiniert VLM- und technische Ergebnisse regelbasiert zur
  Gesamtentscheidung (Abschnitt 3.2e), inkl. der medizinischen
  Zusatzanforderungen aus Abschnitt 1a:
  * ``non_photographic`` -> im Preset medical_strict aussortieren/review
  * ``distinguishing_marks`` -> Einzigmaler werden nie verworfen
    (``distinct_feature``)
  * ``body_parts_visible`` -> Abdeckungs-Boost für noch unbedeckte
    Körperteile (``coverage_boost``)
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Callable, Optional

from .project import Project
from .vlm_client import extract_json, make_client, validate_rating

log = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def load_prompt(mode: str, kind: str = "rating",
                object_type: str = "") -> str:
    """Lädt ein Prompt-Template (editierbar in prompts/).

    Für den Objekt-Modus wird ``{object_type}`` ersetzt.
    """
    name = {
        ("rating", "character"): "rating_character.md",
        ("rating", "style"): "rating_style.md",
        ("rating", "object"): "rating_object.md",
        ("caption", "character"): "caption_character.md",
        ("caption", "style"): "caption_style.md",
        ("caption", "object"): "caption_object.md",
    }[(kind, mode)]
    path = PROMPTS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Prompt-Template fehlt: {path}")
    text = path.read_text(encoding="utf-8")
    if "{object_type}" in text:
        text = text.replace("{object_type}", object_type or "Objekt")
    return text


def _cache_key(image_sha: str, prompt_text: str, model: str) -> str:
    h = hashlib.sha256()
    h.update(image_sha.encode())
    h.update(b"\x00")
    h.update(prompt_text.encode())
    h.update(b"\x00")
    h.update(model.encode())
    return h.hexdigest()


def rate_one(
    project: Project,
    row: Any,
    client: Any,
    cfg: dict,
    prompt_text: str,
    mode: str,
    use_cache: bool = True,
) -> tuple[Optional[dict], Optional[str]]:
    """Bewertet ein einzelnes Bild. Gibt (vlm_dict oder None, fehler) zurück."""
    sha = row["sha256"] or row["path"]
    model = str(cfg.get("vlm", {}).get("model", "mock"))
    key = _cache_key(sha, prompt_text, model)
    if use_cache:
        cached = project.vlm_cache_get(key)
        if cached:
            obj = extract_json(cached)
            if obj:
                return obj, None

    refs = project.get_setting("reference_images", []) or []
    ref_paths = [Path(r) for r in refs] if mode in ("character", "object") \
        else []
    resp = client.rate_image(row["path"], prompt_text, ref_paths)
    if not resp.ok:
        return None, resp.error

    # Retry-Logik bei Parse-/Schemafehlern (zusätzlich zu HTTP-Retries)
    last_text = resp.text
    for attempt in range(int(cfg["vlm"].get("max_retries", 2)) + 1):
        obj = extract_json(last_text)
        if obj is None:
            hint = ("Die vorherige Antwort war kein valides JSON-Objekt. "
                    "Antworte NUR mit dem JSON-Objekt.")
            resp2 = client.rate_image(
                row["path"], prompt_text + "\n\n" + hint, ref_paths
            )
            if resp2.ok:
                last_text = resp2.text
                continue
            return None, "JSON nicht parsebar"
        ok, err = validate_rating(obj, mode)
        if ok:
            project.vlm_cache_put(key, last_text)
            return obj, None
        hint = f"Schema-Fehler: {err}. Korrigiere das JSON und antworte " \
               f"nur mit dem Objekt."
        resp2 = client.rate_image(row["path"],
                                  prompt_text + "\n\n" + hint, ref_paths)
        if not resp2.ok:
            return None, f"Schema-Fehler: {err}"
        last_text = resp2.text
    return None, "Schema nach Retries ungültig"


# ---------------- Gesamtentscheidung ----------------

def combine_decision(row: Any, vlm: Optional[dict], vlm_error: Optional[str],
                     preset: str) -> tuple[str, str, str]:
    """Regelbasierte Gesamtentscheidung aus technischem Stand + VLM.

    Manuelle Overrides und bereits manuell bestätigte Status werden
    nicht angefasst (Aufrufstelle prüft das).
    """
    # VLM-Fehler -> in die manuelle Klärung, aber nicht verwerfen
    if vlm_error or vlm is None:
        return ("auto_review", "vlm_error",
                f"VLM-Bewertung fehlgeschlagen: {vlm_error or 'unbekannt'}")

    issues = [str(i) for i in vlm.get("issues", [])]
    score = float(vlm.get("quality_score", 5))

    # 1) nicht nutztbar
    if not vlm.get("usable", True):
        code = issues[0] if issues else "vlm_unusable"
        return ("auto_reject", code,
                f"VLM: nicht nutzbar — {vlm.get('reason', '')}")

    # 2) Non-Photographic (Charakter/Objekt, medical_strict)
    if preset == "medical_strict" and not vlm.get("is_photographic", True):
        return ("auto_review", "non_photographic",
                "VLM: kein echtes Foto (medical_strict: manuelle Prüfung)")

    # 3) Qualitäts-Score
    if score < 3:
        return ("auto_reject", "vlm_low_quality",
                f"VLM-Score {score:.0f}/10 — {vlm.get('reason', '')}")
    if score < 5:
        return ("auto_review", "vlm_borderline_quality",
                f"VLM-Score {score:.0f}/10 grenzwertig")

    # 4) Widersprüche Technik vs. VLM -> Review
    if row["sharpness"] is not None and row["sharpness"] > 200 \
            and "heavy_blur" in issues:
        return ("auto_review", "contradiction",
                "Technik misst scharf, VLM meldet heavy_blur")

    # 5) Sonst ok (Coverage/Distinct-Boost folgt im Batch-Schritt)
    return ("auto_keep", "vlm_ok",
            vlm.get("reason", "") or "VLM-Bewertung ok")


def _marks_of(v: dict) -> set[str]:
    """Individuelle Merkmale (Charakter: distinguishing_marks,
    Objekt: distinct_features)."""
    raw = v.get("distinguishing_marks") or v.get("distinct_features") or []
    return {str(m).lower() for m in raw}


def _parts_of(v: dict) -> set[str]:
    """Sichtbare Teile (Charakter: body_parts_visible,
    Objekt: object_parts_visible)."""
    raw = v.get("body_parts_visible") or v.get("object_parts_visible") or []
    return {str(p) for p in raw}


def apply_coverage_and_distinct(project: Project) -> dict[str, int]:
    """Globaler Schritt nach der Einzelbewertung (Abschnitt 1a).

    - ``distinct_feature``: Bild zeigt ein individuelles Merkmal, das
      kein anderes behaltenes Bild hat -> sicheres auto_keep.
    - ``coverage_boost``: Bild zeigt einen Teil (Körperpart/Objektteil),
      der im aktuellen Keep-Set noch fehlt -> auto_keep mit Begründung.
    """
    stats = {"distinct": 0, "coverage": 0}
    kept = project.conn.execute(
        """SELECT id, vlm_json FROM images
           WHERE (status = 'auto_keep' OR manual_override = 'keep')
             AND vlm_json IS NOT NULL"""
    ).fetchall()

    seen_marks: set[str] = set()
    covered_parts: set[str] = set()
    for r in kept:
        try:
            v = json.loads(r["vlm_json"])
        except json.JSONDecodeError:
            continue
        seen_marks |= _marks_of(v)
        covered_parts |= _parts_of(v)

    candidates = project.conn.execute(
        """SELECT id, vlm_json FROM images
           WHERE status IN ('auto_review', 'auto_reject', 'new')
             AND manual_override IS NULL AND vlm_json IS NOT NULL"""
    ).fetchall()
    temp_covered = set(covered_parts)
    temp_marks = set(seen_marks)
    for r in candidates:
        try:
            v = json.loads(r["vlm_json"])
        except json.JSONDecodeError:
            continue
        marks = _marks_of(v)
        parts = _parts_of(v)
        new_mark = bool(marks - temp_marks)
        new_part = bool(parts - temp_covered)
        if new_mark:
            project.update_image(
                r["id"], status="auto_keep", reason_code="distinct_feature",
                reason_text="Einzigartiges individuelles Merkmal "
                            f"({', '.join(sorted(marks))}) — darf nicht "
                            "verloren gehen",
            )
            temp_marks |= marks
            temp_covered |= parts
            stats["distinct"] += 1
        elif new_part:
            missing = sorted(parts - temp_covered)
            project.update_image(
                r["id"], status="auto_keep", reason_code="coverage_boost",
                reason_text="Füllt Abdeckungslücke: "
                            f"{', '.join(missing)}",
            )
            temp_covered |= parts
            stats["coverage"] += 1
    return stats


def run_vlm_rating(
    project: Project,
    cfg: dict,
    cancel_flag: Callable[[], bool] = lambda: False,
    job_id: Optional[int] = None,
    parallel: Optional[int] = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Bewertet alle unbewerteten Bilder und wendet die Regeln an."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    mode = project.mode
    preset = project.preset
    object_type = str(project.get_setting("object_type", "") or "")
    prompt_text = load_prompt(mode, "rating", object_type)
    client = make_client(cfg)
    workers = parallel or int(cfg["vlm"].get("parallel_requests", 2))

    rows = project.conn.execute(
        """SELECT id, path, sha256, status, reason_code, reason_text,
                  manual_override, sharpness, vlm_json
           FROM images
           WHERE import_error IS NULL AND vlm_json IS NULL
             AND manual_override IS NULL
           ORDER BY id"""
    ).fetchall()
    total = len(rows)
    if job_id is not None:
        project.job_progress(job_id, 0, f"{total} Bilder zu bewerten")

    done = 0
    errors = 0

    def worker(row: Any) -> tuple[int, Optional[dict], Optional[str]]:
        vlm, err = rate_one(project, row, client, cfg, prompt_text, mode,
                            use_cache)
        return row["id"], vlm, err

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(worker, r): r for r in rows}
        for fut in as_completed(futures):
            if cancel_flag():
                for f in futures:
                    f.cancel()
                if job_id is not None:
                    project.finish_job(job_id, "cancelled", "Abgebrochen")
                break
            row = futures[fut]
            try:
                image_id, vlm, err = fut.result()
            except Exception as exc:  # noqa: BLE001
                errors += 1
                log.warning("Bewertungs-Fehler: %s", exc)
                continue
            done += 1
            # Harte technische Ausschlussgründe werden durch die VLM-
            # Bewertung nicht aufgehoben (manuelle Overrides ohnehin nicht)
            protected = {"duplicate", "redundant", "low_resolution",
                         "subject_blur"}
            if err:
                errors += 1
                if row["reason_code"] in protected:
                    project.update_image(image_id, vlm_error=err)
                else:
                    project.update_image(image_id, vlm_error=err,
                                         status="auto_review",
                                         reason_code="vlm_error",
                                         reason_text=err)
            else:
                project.update_image(image_id, vlm_json=json.dumps(
                    vlm, ensure_ascii=False), vlm_error=None)
                if row["reason_code"] in protected:
                    continue  # Status/Grund darf bleiben
                status, code, text = combine_decision(
                    row, vlm, None, preset
                )
                project.update_image(image_id, status=status,
                                     reason_code=code, reason_text=text)
            if job_id is not None and done % 5 == 0:
                project.job_progress(job_id, done,
                                     f"{done}/{total} bewertet")

    coverage = apply_coverage_and_distinct(project)
    if job_id is not None:
        project.finish_job(
            job_id, "done",
            f"{done} bewertet, {errors} Fehler, "
            f"Coverage/Distinct: {coverage}",
        )
    return {"rated": done, "errors": errors, "coverage": coverage}