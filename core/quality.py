"""Technische Qualitätsmessung (Meilenstein 2).

Misst Schärfe (Laplace-Varianz, normalisiert auf eine Referenzkante),
Belichtung, Kontrast und Mindestauflösung. Läuft auf CPU.
Originale werden nie verändert.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageOps

log = logging.getLogger(__name__)


@dataclass
class QualityMetrics:
    """Technische Messwerte eines Bildes."""

    min_side: int
    sharpness: float          # Laplace-Varianz auf Referenzgröße
    sharpness_center: float   # Laplace-Varianz im zentralen 50%-Ausschnitt
    exposure_mean: float      # mittlerer Helligkeitswert 0–255
    contrast: float           # Standardabweichung der Helligkeit


def _load_grayscale_normalized(path: Path, ref_side: int) -> Optional[np.ndarray]:
    """Lädt das Bild EXIF-korrigiert und skaliert auf die Referenzkante."""
    try:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            img.thumbnail((ref_side, ref_side))
            arr = np.asarray(img.convert("L"))
        return arr
    except Exception as exc:  # noqa: BLE001
        log.warning("Konnte %s nicht laden: %s", path, exc)
        return None


def compute_metrics(path: str | Path, ref_side: int = 1024) -> Optional[QualityMetrics]:
    """Berechnet alle technischen Messwerte für ein Bild (CPU)."""
    path = Path(path)
    try:
        with Image.open(path) as img:
            img_t = ImageOps.exif_transpose(img)
            width, height = img_t.size
    except Exception as exc:  # noqa: BLE001
        log.warning("Metrik-Loading fehlgeschlagen bei %s: %s", path, exc)
        return None

    gray = _load_grayscale_normalized(path, ref_side)
    if gray is None:
        return None

    # Schärfe: Varianz des Laplace-Operators (normalisiert via ref_side)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    sharpness = float(lap.var())

    # Lokale Schärfe: zentraler 50%-Ausschnitt (Motivnah)
    h, w = gray.shape
    y0, y1 = h // 4, h - h // 4
    x0, x1 = w // 4, w - w // 4
    center = gray[y0:y1, x0:x1]
    if center.size > 0:
        sharpness_center = float(cv2.Laplacian(center, cv2.CV_64F).var())
    else:
        sharpness_center = sharpness

    exposure_mean = float(gray.mean())
    contrast = float(gray.std())

    return QualityMetrics(
        min_side=min(width, height),
        sharpness=sharpness,
        sharpness_center=sharpness_center,
        exposure_mean=exposure_mean,
        contrast=contrast,
    )


def is_upscale_suspect(min_side: int, sharpness: float,
                       ref_side: int = 1024) -> bool:
    """Einfache Heuristik: große Datei-Auflösung bei niedriger Kantenenergie.

    Ein hochskaliertes (interpoliertes) Bild hat oft viele Pixel, aber
    wenig echte High-Frequency-Details. Grobe Erkennung, ohne Anspruch
    auf Vollständigkeit.
    """
    # sehr niedrige Laplace-Varianz bei ansonsten „großem" Bild
    return min_side >= ref_side and sharpness < 8.0