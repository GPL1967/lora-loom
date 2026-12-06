"""OpenAI-kompatibler VLM-Client + Mock-Client (Meilenstein 4).

- Chat-Completions mit Base64-Bildern (auf konfigurierbare Maximalkante
  skaliert), Retries bei Timeout/JSON-Parse-Fehler.
- Healthcheck gegen den konfigurierten lokalen Endpoint.
- ``MockVLMClient`` macht die gesamte Pipeline ohne Modellserver
  testbar (deterministische, dateinamenbasierte Antworten).

Es werden ausschließlich der in config.yaml konfigurierte lokale
Endpoint und (einmalig beim ersten Bedarf) Modelldateien von
HuggingFace geladen — keine Bilddaten verlassen den Rechner.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageOps

log = logging.getLogger(__name__)


@dataclass
class VLMResponse:
    ok: bool
    text: str = ""
    error: str = ""


def encode_image_base64(path: str | Path, max_side: int = 1024) -> str:
    """Lädt ein Bild, wendet EXIF an, skaliert und codiert als Base64-JPEG."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        img.thumbnail((max_side, max_side))
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class VLMClient:
    """Minimaler Client für die Chat-Completions-API (OpenAI-kompatibel)."""

    def __init__(self, cfg: dict) -> None:
        v = cfg.get("vlm", {})
        self.endpoint = str(v.get("endpoint", "")).rstrip("/")
        self.api_key = str(v.get("api_key", ""))
        self.model = str(v.get("model", ""))
        self.timeout = float(v.get("timeout_seconds", 120))
        self.max_retries = int(v.get("max_retries", 2))
        self.image_max_side = int(v.get("image_max_side", 1024))

    # ---------------- Health ----------------

    def healthcheck(self) -> tuple[bool, str]:
        """Prüft, ob der Server erreichbar ist (GET /models)."""
        try:
            import httpx
            r = httpx.get(
                f"{self.endpoint}/models",
                headers=self._headers(),
                timeout=10,
            )
            if r.status_code == 200:
                try:
                    models = [m.get("id") for m in r.json().get("data", [])]
                    return True, f"Verbunden. Verfügbare Modelle: " \
                                 f"{', '.join(models[:5]) or '?'}"
                except Exception:  # noqa: BLE001
                    return True, "Verbunden (Modellliste nicht lesbar)"
            return False, f"Server antwortete mit HTTP {r.status_code}"
        except Exception as exc:  # noqa: BLE001
            return False, f"Nicht erreichbar: {exc}"

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    # ---------------- Chat ----------------

    def rate_image(
        self,
        image_path: str | Path,
        prompt_text: str,
        reference_images: Optional[list[Path]] = None,
    ) -> VLMResponse:
        """Schickt ein Bild + Prompt und gibt die Rohtext-Antwort zurück."""
        try:
            import httpx
        except ImportError:
            return VLMResponse(False, error="httpx nicht installiert")

        content: list[dict[str, Any]] = [{"type": "text",
                                          "text": prompt_text}]
        if reference_images:
            for ref in reference_images[:3]:
                try:
                    content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/jpeg;base64,"
                                   + encode_image_base64(ref,
                                                         self.image_max_side)
                        },
                    })
                except Exception as exc:  # noqa: BLE001
                    log.warning("Referenzbild %s unlesbar: %s", ref, exc)
        try:
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": "data:image/jpeg;base64,"
                           + encode_image_base64(image_path,
                                                 self.image_max_side)
                },
            })
        except Exception as exc:  # noqa: BLE001
            return VLMResponse(False, error=f"Bild unlesbar: {exc}")

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.1,
            "max_tokens": 800,
        }
        last_err = ""
        for attempt in range(self.max_retries + 1):
            try:
                r = httpx.post(
                    f"{self.endpoint}/chat/completions",
                    headers=self._headers(),
                    json=payload,
                    timeout=self.timeout,
                )
                if r.status_code != 200:
                    last_err = f"HTTP {r.status_code}: {r.text[:200]}"
                    continue
                text = r.json()["choices"][0]["message"]["content"]
                return VLMResponse(True, text=text)
            except Exception as exc:  # noqa: BLE001
                last_err = f"{type(exc).__name__}: {exc}"
                log.warning("VLM-Anfrage Versuch %d fehlgeschlagen: %s",
                            attempt + 1, last_err)
        return VLMResponse(False, error=last_err)


class MockVLMClient:
    """Deterministischer Mock ohne Netzwerk — für Tests und Demo.

    Antwortet abhängig vom Dateinamen:
    - 'unscharf'/'blur'  -> heavy_blur, usable=false
    - 'klein'/'small'    -> usable=false, cropped_subject
    - 'kunst'/'ai'/' illustration' -> non_photographic
    - sonst              -> gutes Bild (quality 8, alle Körperteile)
    """

    def healthcheck(self) -> tuple[bool, str]:
        return True, "Mock-Client aktiv (kein Server nötig)"

    def rate_image(
        self,
        image_path: str | Path,
        prompt_text: str,
        reference_images: Optional[list[Path]] = None,
    ) -> VLMResponse:
        name = Path(image_path).name.lower()
        base = {
            "usable": True,
            "quality_score": 8,
            "issues": [],
            "subject_visible": True,
            "pose_or_angle": "front",
            "shot_type": "portrait",
            "reason": "Mock: Standardantwort",
            "is_photographic": True,
            "body_parts_visible": ["Gesicht_front", "Oberkoerper"],
            "distinguishing_marks": [],
            "physiognomy_notes": "",
            "matches_reference": None,
            "single_character": True,
            "face_visible": True,
            "identity_consistent": None,
            "style_consistency": 8,
            "dominant_style_notes": "Mock-Stil",
            "content_is_style_defining": True,
            "object_parts_visible": ["Front", "Gesamtansicht"],
            "distinct_features": [],
            "condition_notes": "Mock: gut erhalten",
            "single_object": True,
            "object_type_match": "Mock-Objekt",
        }
        if "unscharf" in name or "blur" in name:
            base.update(usable=False, quality_score=2,
                        issues=["heavy_blur", "subject_blur"],
                        reason="Mock: unscharf")
        elif "klein" in name or "small" in name:
            base.update(usable=False, quality_score=3,
                        issues=["cropped_subject"],
                        reason="Mock: zu klein")
        elif any(k in name for k in ("kunst", "ai_", "_ai", "illustration",
                                     "zeichnung")):
            base.update(is_photographic=False,
                        issues=["non_photographic",
                                "low_quality_ai_artifacts"],
                        reason="Mock: kein Foto")
        elif "narbe" in name or "mal" in name:
            base["distinguishing_marks"] = ["Narbe_am_Unterarm"]
            base["physiognomy_notes"] = "Mock: eindeutige Identifikationsmerkmale"
        return VLMResponse(True, text=json.dumps(base, ensure_ascii=False))


def make_client(cfg: dict):
    """Erzeugt den konfigurierten Client (echt oder Mock)."""
    if cfg.get("vlm", {}).get("use_mock"):
        return MockVLMClient()
    return VLMClient(cfg)


# ---------------- JSON-Validierung ----------------

_RATING_REQUIRED = {
    "usable": bool,
    "quality_score": (int, float),
    "issues": list,
    "subject_visible": bool,
    "pose_or_angle": str,
    "shot_type": str,
    "reason": str,
}

_RATING_CHAR_EXTRA = {
    "is_photographic": bool,
    "body_parts_visible": list,
    "distinguishing_marks": list,
    "physiognomy_notes": str,
}

_RATING_STYLE_EXTRA = {
    "style_consistency": (int, float),
    "dominant_style_notes": str,
    "content_is_style_defining": bool,
}

_RATING_OBJECT_EXTRA = {
    "is_photographic": bool,
    "object_parts_visible": list,
    "distinct_features": list,
    "condition_notes": str,
    "single_object": bool,
}


def extract_json(text: str) -> Optional[dict]:
    """Extrahiert das erste JSON-Objekt aus einer Model-antwort."""
    text = text.strip()
    # direkt?
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # aus Codeblock oder Text?
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def validate_rating(obj: dict, mode: str = "character") -> tuple[bool, str]:
    """Prüft Schema + Wertebereiche. Gibt (ok, fehlermeldung) zurück."""
    required = dict(_RATING_REQUIRED)
    if mode == "character":
        required.update(_RATING_CHAR_EXTRA)
    elif mode == "object":
        required.update(_RATING_OBJECT_EXTRA)
    else:
        required.update(_RATING_STYLE_EXTRA)
    for key, typ in required.items():
        if key not in obj:
            return False, f"Feld fehlt: {key}"
        if not isinstance(obj[key], typ) and not (
            isinstance(obj[key], (int, float)) and typ is bool
        ):
            # bool ist Unterklasse von int — separate Prüfung
            if typ is bool and not isinstance(obj[key], bool):
                return False, f"Feld {key} muss bool sein"
            if typ is not bool and isinstance(obj[key], bool):
                return False, f"Feld {key} darf kein bool sein"
    qs = obj["quality_score"]
    if not (1 <= qs <= 10):
        return False, f"quality_score außerhalb 1–10: {qs}"
    if mode == "style":
        sc = obj["style_consistency"]
        if not (1 <= sc <= 10):
            return False, f"style_consistency außerhalb 1–10: {sc}"
    return True, ""