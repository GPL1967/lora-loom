"""Embedding-Clustering für ähnliche/redundante Bilder (Meilenstein 3).

- Bild-Embeddings über ein lokales CLIP-Modell (sentence-transformers
  oder open_clip), Läuft auf CPU.
- Clustering: Schwellwert-Graph (Connected Components via Union-Find)
  oder Agglomerative Clustering (sklearn), combined mit pHash-Paaren.
- Pro Cluster wird ein Vertreter nach Qualitätsscore vorgeschlagen;
  die übrigen werden als ``redundant`` markiert (Status auto_reject),
  außer bei manual_override oder wenn mehr Bilder pro Cluster behalten
  werden sollen (keep_per_cluster, bis N).

Hinweis offline: Das Embedding-Modell wird beim ersten Bedarf einmalig
von HuggingFace geladen und danach lokal gecacht. Danach läuft alles
offline. Bilddaten verlassen zu keinem Zeitpunkt den Rechner.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from .dedupe import find_near_duplicates, hamming_distance
from .project import Project

log = logging.getLogger(__name__)

_MODEL_CACHE: dict[str, Any] = {}


def load_embedding_model(cfg: dict):
    """Lädt (einmalig) das konfigurierte Embedding-Modell auf CPU."""
    cl = cfg.get("clustering", {})
    kind = str(cl.get("embedding_model", "clip")).lower()
    device = str(cl.get("device", "cpu"))
    key = f"{kind}:{cl.get('clip_model_name', '')}:{cl.get('clip_pretrained', '')}"
    if kind == "clip":
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        try:
            import open_clip
            model_name = cl.get("clip_model_name", "ViT-B-32")
            pretrained = cl.get("clip_pretrained", "openai")
            model, _, preprocess = open_clip.create_model_and_transforms(
                model_name, pretrained=pretrained, device=device
            )
            model.eval()
            _MODEL_CACHE[key] = ("open_clip", model, preprocess)
            log.info("open_clip %s/%s geladen (%s)", model_name,
                     pretrained, device)
        except ImportError:
            log.warning("open_clip nicht installiert — nutze "
                        "sentence-transformers Fallback")
            kind = "sentence-transformers"
    if kind == "sentence-transformers":
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(
            "sentence-transformers/clip-ViT-B-32", device=device
        )
        _MODEL_CACHE[key] = ("st", model, None)
        log.info("sentence-transformers CLIP ViT-B-32 geladen (%s)", device)
        return _MODEL_CACHE[key]
    raise ValueError(f"Unbekanntes embedding_model: {kind}")


def _encode_batch(model_bundle: tuple, paths: list[Path]) -> np.ndarray:
    """Kodiert eine Liste von Bildern zu normalisierten Vektoren."""
    kind, model, preprocess = model_bundle
    from PIL import Image, ImageOps

    if kind == "open_clip":
        import torch
        tensors = []
        for p in paths:
            with Image.open(p) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                tensors.append(preprocess(img))
        batch = torch.stack(tensors)
        with torch.no_grad():
            feats = model.encode_image(batch)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype(np.float32)

    # sentence-transformers
    imgs = []
    for p in paths:
        with Image.open(p) as img:
            imgs.append(ImageOps.exif_transpose(img).convert("RGB"))
    vecs = model.encode(imgs, batch_size=16, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False)
    return np.asarray(vecs, dtype=np.float32)


def compute_embeddings(
    project: Project,
    cfg: dict,
    cancel_flag: Callable[[], bool] = lambda: False,
    job_id: Optional[int] = None,
    force: bool = False,
) -> dict[str, int]:
    """Berechnet Embeddings für alle Bilder ohne (Cache in DB)."""
    stats = {"embedded": 0, "skipped": 0, "errors": 0}
    rows = project.conn.execute(
        """SELECT id, path, embedding FROM images
           WHERE import_error IS NULL ORDER BY id"""
    ).fetchall()
    todo = [r for r in rows if force or r["embedding"] is None]
    stats["skipped"] = len(rows) - len(todo)
    if not todo:
        return stats

    try:
        bundle = load_embedding_model(cfg)
    except Exception as exc:  # noqa: BLE001
        log.error("Embedding-Modell nicht ladbar: %s", exc)
        stats["errors"] = len(todo)
        if job_id is not None:
            project.finish_job(
                job_id, "error",
                f"Embedding-Modell nicht verfügbar: {exc}",
            )
        return stats

    total = len(todo)
    batch_size = 16
    for start in range(0, total, batch_size):
        if cancel_flag():
            if job_id is not None:
                project.finish_job(job_id, "cancelled", "Abgebrochen")
            return stats
        batch = todo[start:start + batch_size]
        paths = [Path(r["path"]) for r in batch]
        try:
            vecs = _encode_batch(bundle, paths)
        except Exception as exc:  # noqa: BLE001 – Batch-Fehler abfangen
            log.warning("Embedding-Batch fehlgeschlagen: %s", exc)
            # einzeln versuchen, damit ein kaputtes Bild nicht alles killt
            for r, p in zip(batch, paths):
                try:
                    vec = _encode_batch(bundle, [p])
                    project.update_image(
                        r["id"], embedding=vec.tobytes()
                    )
                    stats["embedded"] += 1
                except Exception:  # noqa: BLE001
                    stats["errors"] += 1
            continue
        for r, vec in zip(batch, vecs):
            project.update_image(r["id"], embedding=vec.tobytes())
            stats["embedded"] += 1
        if job_id is not None:
            project.job_progress(
                job_id, min(start + batch_size, total),
                f"{min(start + batch_size, total)}/{total} eingebettet",
            )
    if job_id is not None:
        project.finish_job(job_id, "done", str(stats))
    return stats


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def quality_score(sharpness: Optional[float], min_side: Optional[int],
                  vlm_score: Optional[float] = None) -> float:
    """Einfacher Qualitätsscore für die Vertreter-Wahl.

    Kombination aus normalisierter Schärfe, Auflösung und (falls
    vorhanden) VLM-Qualitätsbewertung. Später (M4) fließt
    ``vlm_score`` automatisch ein.
    """
    parts: list[float] = []
    if sharpness is not None:
        parts.append(min(sharpness / 500.0, 1.0))
    if min_side:
        parts.append(min(min_side / 1024.0, 1.0))
    if vlm_score is not None:
        parts.append(max(0.0, min(vlm_score / 10.0, 1.0)))
    if not parts:
        return 0.0
    return float(sum(parts) / len(parts))


def build_clusters(
    project: Project,
    cfg: dict,
    cancel_flag: Callable[[], bool] = lambda: False,
    job_id: Optional[int] = None,
) -> dict[str, Any]:
    """Baut Cluster und markiert Redundanz.

    Vereinigt (a) Embedding-Ähnlichkeit >= Schwellwert und
    (b) pHash-Beinahe-Duplikate. Pro Cluster bleiben die ersten
    ``keep_per_cluster`` Bilder nach Qualitätsscore; der Rest wird
    als ``redundant`` markiert (außer manual_override).
    """
    cl = cfg.get("clustering", {})
    nd = cfg.get("near_duplicate", {})
    sim_threshold = float(cl.get("similarity_threshold", 0.90))
    # Projekt-Slider hat Vorrang vor Config
    keep_per = max(1, int(
        project.get_setting("keep_per_cluster",
                            cl.get("keep_per_cluster", 1))
    ))
    hamming = int(nd.get("hamming_threshold", 6))

    rows = project.conn.execute(
        """SELECT id, embedding, phash, sharpness, min_side, vlm_json,
                  manual_override
           FROM images
           WHERE import_error IS NULL
           ORDER BY id"""
    ).fetchall()
    n = len(rows)
    if n == 0:
        return {"clusters": 0, "redundant": 0}

    uf = _UnionFind(n)

    # (a) Embedding-Similarity
    have_emb = [i for i, r in enumerate(rows) if r["embedding"]]
    if cl.get("enabled", True) and len(have_emb) >= 2:
        dim = len(rows[have_emb[0]]["embedding"]) // 4
        mat = np.zeros((len(have_emb), dim), dtype=np.float32)
        for k, i in enumerate(have_emb):
            mat[k] = np.frombuffer(rows[i]["embedding"], dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        mat = mat / norms
        sim = mat @ mat.T
        ii, jj = np.where(sim >= sim_threshold)
        for a, b in zip(ii, jj):
            if a < b:
                uf.union(have_emb[a], have_emb[b])
        if cancel_flag():
            return {"cancelled": True}

    # (b) pHash-Paare
    for a_id, b_id, _dist in find_near_duplicates(project, hamming):
        ia = next((i for i, r in enumerate(rows) if r["id"] == a_id), None)
        ib = next((i for i, r in enumerate(rows) if r["id"] == b_id), None)
        if ia is not None and ib is not None:
            uf.union(ia, ib)

    # Cluster bilden
    groups: dict[int, list[int]] = {}
    for i, r in enumerate(rows):
        groups.setdefault(uf.find(i), []).append(i)

    cluster_no = 0
    redundant_marked = 0
    import json as _json

    for members in groups.values():
        if len(members) < 2:
            continue  # Einzelbilder brauchen keine Cluster-ID
        cluster_no += 1
        # Vertreter-Wahl nach Qualitätsscore (inkl. VLM falls vorhanden)
        def score_for(i: int) -> float:
            r = rows[i]
            vlm_score = None
            if r["vlm_json"]:
                try:
                    vlm_score = float(
                        _json.loads(r["vlm_json"]).get("quality_score", 0)
                    ) or None
                except Exception:  # noqa: BLE001
                    vlm_score = None
            return quality_score(r["sharpness"], r["min_side"], vlm_score)

        ranked = sorted(members, key=score_for, reverse=True)
        keepers = set(ranked[:keep_per])
        for pos, i in enumerate(members):
            r = rows[i]
            project.update_image(r["id"], cluster_id=cluster_no)
            if i in keepers:
                continue
            if r["manual_override"]:
                continue  # manuelle Entscheidung hat Vorrang
            # Vertreter-Name für die Begründung
            rep = rows[ranked[0]]
            project.update_image(
                r["id"],
                status="auto_reject",
                reason_code="redundant",
                reason_text=(
                    f"Cluster {cluster_no}: ähnliche Bilder vorhanden, "
                    f"Vertreter behalten (Score "
                    f"{score_for(ranked[0]):.2f} vs. {score_for(i):.2f})"
                ),
            )
            redundant_marked += 1
    log.info("Cluster: %d Cluster, %d redundant markiert",
             cluster_no, redundant_marked)
    return {"clusters": cluster_no, "redundant": redundant_marked}