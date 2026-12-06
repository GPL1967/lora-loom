"""Caption-Generierung + Nachbearbeitung (Meilenstein 6).

- Zielmodell-Profile als YAML in ``profiles/`` (ohne Codeänderung
  erweiterbar)
- Prompt = Modus-Regel (prompts/caption_*.md) × Profil × Länge ×
  Zusatzhinweise × Triggerwort-Position
- Nachbearbeitung: Whitespace, Triggerwort-Position erzwingen,
  doppelte Tags entfernen, Verbotsliste filtern
- Vorschau an Beispielbildern vor dem Batch; Batch mit Resume
- Warnungen: leere Caption, zu lang, Triggerwort fehlt
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import yaml

from .project import Project
from .rating import load_prompt
from .vlm_client import VLMResponse, make_client

log = logging.getLogger(__name__)

PROFILES_DIR = Path(__file__).resolve().parent.parent / "profiles"

LENGTH_WORDS = {
    "kurz": "1–2 Sätze, knapp",
    "mittel": "2–4 Sätze",
    "lang": "ausführlicher Absatz, viele Details",
}

# Gängige Wörter, bei denen das Triggerwort warnen soll
COMMON_WORDS = {
    "person", "man", "woman", "image", "photo", "picture", "test",
    "bild", "mann", "frau",
}


@dataclass
class CaptionSettings:
    trigger: str = "sks_char"
    profile: str = "krea2"
    length: str = "mittel"          # kurz/mittel/lang
    extra_hints: str = ""
    position: str = "anfang"        # anfang/ende
    describe_fixed_features: bool = False   # Charakter: feste Merkmale
    describe_style_words: bool = False      # Stil: Stilwörter erlauben
    forbidden_words: list[str] = field(default_factory=list)

    @classmethod
    def from_project(cls, project: Project) -> "CaptionSettings":
        s = cls()
        s.trigger = str(project.get_setting("trigger_word", s.trigger))
        s.profile = str(project.get_setting("caption_profile", s.profile))
        s.length = str(project.get_setting("caption_length", s.length))
        s.extra_hints = str(project.get_setting("caption_extra_hints", ""))
        s.position = str(project.get_setting("caption_position", s.position))
        s.describe_fixed_features = bool(
            project.get_setting("caption_describe_fixed", False)
        )
        s.describe_style_words = bool(
            project.get_setting("caption_describe_style", False)
        )
        s.forbidden_words = list(
            project.get_setting("caption_forbidden", []) or []
        )
        return s

    def save_to_project(self, project: Project) -> None:
        project.set_setting("trigger_word", self.trigger)
        project.set_setting("caption_profile", self.profile)
        project.set_setting("caption_length", self.length)
        project.set_setting("caption_extra_hints", self.extra_hints)
        project.set_setting("caption_position", self.position)
        project.set_setting("caption_describe_fixed",
                            self.describe_fixed_features)
        project.set_setting("caption_describe_style",
                            self.describe_style_words)
        project.set_setting("caption_forbidden", self.forbidden_words)


def validate_trigger(trigger: str) -> list[str]:
    """Prüft das Triggerwort; gibt Warnungen zurück (leer = ok)."""
    warnings: list[str] = []
    if not trigger or not trigger.strip():
        return ["Triggerwort ist leer."]
    if " " in trigger.strip():
        warnings.append("Triggerwort enthält Leerzeichen — besser ein "
                        "eindeutiges Einzel-Token (z. B. ohwx_char).")
    if trigger.strip().lower() in COMMON_WORDS:
        warnings.append("Triggerwort ist ein gängiges Wort — Risiko "
                        "unbeabsichtigter Assoziationen.")
    if not re.match(r"^[A-Za-z0-9_\-]+$", trigger.strip()):
        warnings.append("Unerwartete Zeichen im Triggerwort "
                        "(erlaubt: Buchstaben, Zahlen, _, -).")
    return warnings


def load_profiles() -> dict[str, dict]:
    """Lädt alle Profil-YAML-Dateien aus profiles/."""
    profiles: dict[str, dict] = {}
    if not PROFILES_DIR.exists():
        return profiles
    for path in sorted(PROFILES_DIR.glob("*.yaml")):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
            name = str(data.get("name", path.stem))
            data["_file"] = str(path)
            profiles[name] = data
        except Exception as exc:  # noqa: BLE001
            log.warning("Profil %s unlesbar: %s", path, exc)
    return profiles


def build_caption_prompt(
    mode: str,
    profile: dict,
    settings: CaptionSettings,
    object_type: str = "",
) -> str:
    """Kombiniert Modus-Regeln × Profil × Länge × Hinweise."""
    template = load_prompt(mode, "caption", object_type)
    cap = profile.get("caption", {}) or {}
    language = cap.get("language", "englisch")
    if settings.length == "auto":
        length = LENGTH_WORDS.get(
            str(cap.get("length_default", "mittel")), "2–4 Sätze"
        )
    else:
        length = LENGTH_WORDS.get(settings.length, settings.length)
    style = cap.get("style", "")
    structure = cap.get("structure", "")
    profile_block = (
        f"\n**Profil-Vorgaben ({profile.get('display_name', '?')}):**\n"
        f"- Stil: {style}\n"
        + (f"- Struktur: {structure}\n" if structure else "")
        + (f"- Max. Länge: {cap['max_words']} Wörter\n"
           if cap.get("max_words") else "")
    )
    if mode in ("character", "object"):
        # Ohne Checkbox: keine dauerhaften Merkmale beschreiben
        fixed_rule = ("" if not settings.describe_fixed_features else
                      " (Der Nutzer hat 'Feste Merkmale mit beschreiben' "
                      "AKTIVIERT — in diesem Fall sind auch dauerhafte "
                      "Merkmale wie Haar-/Augenfarbe und Körperbau zu "
                      "nennen.)")
    else:
        fixed_rule = ("" if not settings.describe_style_words else
                      " (Der Nutzer hat das Beschreiben von Stilwörtern "
                      "explizit AKTIVIERT.)")
    position = "am Anfang" if settings.position == "anfang" else "am Ende"
    prompt = template.format(
        trigger=settings.trigger.strip(),
        position=position,
        length=length,
        language=language,
        extra_hints=settings.extra_hints.strip() or "(keine)",
        fixed_rule=fixed_rule,
        style_rule=fixed_rule,
    )
    return prompt + profile_block


def postprocess_caption(
    text: str,
    settings: CaptionSettings,
) -> tuple[str, list[str]]:
    """Nachbearbeitung: Whitespace, Triggerwort-Position, Duplikate,
    Verbotsliste. Gibt (Caption, Warnungen) zurück."""
    warnings: list[str] = []
    t = (text or "").strip()
    # Markdown-Reste / Anführungszeichen / Einleitungen entfernen
    t = re.sub(r"^```[a-z]*\s*|\s*```$", "", t)
    t = re.sub(r'^(caption|antwort|hier ist die caption)\s*[:\-]\s*',
               "", t, flags=re.IGNORECASE)
    t = t.strip().strip('"\'')
    # Doppelte Tags/Phrasen entfernen (bei Tag-Stil)
    parts = [p.strip() for p in t.split(",")]
    seen: set[str] = set()
    deduped: list[str] = []
    for p in parts:
        key = p.lower()
        if key and key not in seen:
            seen.add(key)
            deduped.append(p)
    t = ", ".join(deduped)
    # Whitespace bereinigen
    t = re.sub(r"\s+", " ", t).strip()
    # Verbotsliste filtern
    if settings.forbidden_words:
        pattern = re.compile(
            "|".join(re.escape(w) for w in settings.forbidden_words),
            re.IGNORECASE,
        )
        removed = pattern.findall(t)
        if removed:
            t = pattern.sub("", t)
            t = re.sub(r"\s+,", ",", t)
            t = re.sub(r"\s+", " ", t).strip(" ,")
            warnings.append(f"Verbotsliste entfernt: {removed}")
    # Triggerwort-Position erzwingen
    trigger = settings.trigger.strip()
    if trigger:
        low = t.lower()
        if trigger.lower() not in low:
            warnings.append("Triggerwort fehlt in der Caption.")
            if settings.position != "ende":
                t = f"{trigger}, {t}"
        elif settings.position != "ende":
            # ans Anfang verschieben
            idx = low.find(trigger.lower())
            if idx != 0:
                before = t[:idx].strip(" ,")
                rest = t[idx:]
                # Triggerwort nur einmal am Anfang
                t = f"{trigger}, {rest}"
                if before:
                    warnings.append("Triggerwort stand nicht am Anfang — "
                                    "verschoben.")
    if not t:
        warnings.append("Caption ist leer.")
    return t, warnings


def generate_caption(
    client: Any,
    image_path: str | Path,
    prompt: str,
    max_retries: int = 2,
) -> VLMResponse:
    """Erzeugt eine Caption mit Wiederholungen bei Leere/Markdown."""
    resp = client.rate_image(image_path, prompt)
    attempts = 0
    while resp.ok and attempts < max_retries:
        text = (resp.text or "").strip()
        if text and not text.startswith("```") and "\n" not in text[:40]:
            return resp
        # Ungewöhnliche Antwort -> einmal nachfragen
        resp = client.rate_image(
            image_path,
            prompt + "\n\nWICHTIG: Antworte NUR mit der Caption selbst, "
                     "ohne Markdown, ohne Einleitung, eine Zeile.",
        )
        attempts += 1
    return resp


def kept_images(project: Project) -> list[Any]:
    """Alle als behalten geltenden Bilder (auto oder manuell)."""
    return project.conn.execute(
        """SELECT * FROM images
           WHERE (status = 'auto_keep' OR manual_override = 'keep')
             AND import_error IS NULL
           ORDER BY id"""
    ).fetchall()


def preview_captions(
    project: Project,
    cfg: dict,
    settings: CaptionSettings,
    count: int = 5,
) -> list[tuple[str, str, list[str]]]:
    """Test-Captions für bis zu ``count`` Beispielbilder (nicht batchend)."""
    profiles = load_profiles()
    profile = profiles.get(settings.profile)
    if profile is None:
        raise ValueError(f"Unbekanntes Profil: {settings.profile}")
    prompt = build_caption_prompt(
        project.mode, profile, settings,
        object_type=str(project.get_setting("object_type", "") or ""),
    )
    client = make_client(cfg)
    rows = kept_images(project)[:count]
    out: list[tuple[str, str, list[str]]] = []
    for row in rows:
        resp = generate_caption(client, row["path"], prompt)
        if not resp.ok:
            out.append((row["path"], "", [f"Fehler: {resp.error}"]))
            continue
        caption, warnings = postprocess_caption(resp.text, settings)
        out.append((row["path"], caption, warnings))
    return out


def run_caption_batch(
    project: Project,
    cfg: dict,
    settings: CaptionSettings,
    cancel_flag: Callable[[], bool] = lambda: False,
    job_id: Optional[int] = None,
    force: bool = False,
) -> dict[str, Any]:
    """Batch über alle behaltenen Bilder; bereits captionte werden
    übersprungen (Resume), außer force=True oder manuell edited."""
    profiles = load_profiles()
    profile = profiles.get(settings.profile)
    if profile is None:
        raise ValueError(f"Unbekanntes Profil: {settings.profile}")
    prompt = build_caption_prompt(
        project.mode, profile, settings,
        object_type=str(project.get_setting("object_type", "") or ""),
    )
    client = make_client(cfg)
    rows = kept_images(project)
    existing = project.get_captions()

    todo = []
    for row in rows:
        cap = existing.get(row["id"])
        # Resume: vorhandene Captions (auch manuell editierte) werden
        # nur mit force=True überschrieben
        if cap is not None and not force:
            continue
        todo.append(row)

    if job_id is not None:
        project.job_progress(job_id, 0, f"{len(todo)} Bilder zu captionen")

    done = 0
    errors = 0
    for row in todo:
        if cancel_flag():
            if job_id is not None:
                project.finish_job(job_id, "cancelled", "Abgebrochen")
            break
        try:
            resp = generate_caption(client, row["path"], prompt)
            if not resp.ok:
                errors += 1
                log.warning("Caption-Fehler bei %s: %s", row["path"],
                            resp.error)
                continue
            caption, warnings = postprocess_caption(resp.text, settings)
            project.set_caption(row["id"], caption,
                                "; ".join(warnings))
            done += 1
        except Exception as exc:  # noqa: BLE001 – Einzelbild abfangen
            errors += 1
            log.warning("Caption-Fehler bei %s: %s", row["path"], exc)
        if job_id is not None and done % 5 == 0:
            project.job_progress(job_id, done, f"{done}/{len(todo)}")

    if job_id is not None:
        project.finish_job(job_id, "done",
                           f"{done} Captions, {errors} Fehler")
    return {"captioned": done, "errors": errors, "total": len(rows)}