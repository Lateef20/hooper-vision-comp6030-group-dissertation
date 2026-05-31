"""ReID embedding via torchreid OSNet — lazy-loaded.

OSNet x1.0 is the default. For non-uniformed pickup-game players
the larger backbone is the single biggest quality lever: Market-1501 Rank-1
jumps from ~88% (x0.25) to ~94% (x1.0). Override with `HOOPS_REID_MODEL` env
var if a different backbone is needed (e.g. `osnet_x0_25` for speed,
`resnet50_ibn_a` for outdoor lighting robustness).

If torchreid isn't installed, we fall back to a deterministic HSV-histogram
embedding so team-mode still works for development without the optional dep.

Additionally provides:
  • `update_ema`             — Exponential moving average gallery update
  • `aggregate_exemplars`    — Pick N most-diverse crops as gallery exemplars
  • `max_similarity_to_set`  — Cosine sim of one embedding vs a set
"""
from __future__ import annotations

import logging
import os

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_OSNET_MODEL = None
_OSNET_AVAILABLE: bool | None = None
_DEVICE = "cpu"

# Override-able via env var. osnet_x1_0 is default after research showed
# the x0.25 backbone was the dominant accuracy bottleneck for non-uniformed
# basketball tracking. Same torchreid API for either backbone.
_MODEL_NAME = os.environ.get("HOOPS_REID_MODEL", "osnet_x1_0")

# EMA decay for online gallery updates. 0.9 means a new observation
# contributes 10% to the running mean each frame — last ~30 frames
# dominate the embedding while older history fades. Tuned from
# StrongSORT's α=0.95 down to 0.9 because pickup-game players move/rotate
# faster than pedestrians; the gallery should adapt more quickly.
EMA_ALPHA = 0.9

# How many exemplars to keep per identity. 8 is a good balance:
# enough diversity to cover frontal/side/back poses + the shooting pose,
# small enough to keep per-frame matching cheap.
EXEMPLAR_CAP = 8


def _try_load_osnet() -> bool:
    """Load the configured torchreid backbone. Returns True on success.

    `FeatureExtractor` lives in different places depending on which torchreid
    is installed:
      • KaiyangZhou's 1.4.0 (github):  torchreid.utils.FeatureExtractor
      • The PyPI torchreid 0.2.5 fork: torchreid.reid.utils.FeatureExtractor
    """
    global _OSNET_MODEL, _OSNET_AVAILABLE, _DEVICE
    if _OSNET_AVAILABLE is not None:
        return _OSNET_AVAILABLE
    try:
        import torch
        import torchreid  # noqa: F401

        FeatureExtractor = None
        try:
            from torchreid.utils import FeatureExtractor
        except ImportError:
            from torchreid.reid.utils import FeatureExtractor

        _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        _OSNET_MODEL = FeatureExtractor(
            model_name=_MODEL_NAME,
            model_path="",
            device=_DEVICE,
        )
        _OSNET_AVAILABLE = True
        logger.info("torchreid %s loaded on %s", _MODEL_NAME, _DEVICE)
    except Exception as exc:
        logger.warning(
            "torchreid not available (%s) — falling back to HSV histogram ReID. "
            "Install torchreid to enable proper appearance ReID.",
            exc,
        )
        _OSNET_AVAILABLE = False
    return _OSNET_AVAILABLE


def _hsv_embedding(crop: np.ndarray) -> np.ndarray:
    """Fallback embedding: per-channel HSV histograms on torso strip."""
    if crop.size == 0:
        return np.zeros(48, dtype=np.float32)
    h, w = crop.shape[:2]
    torso = crop[h // 4: 3 * h // 4, w // 6: 5 * w // 6]
    if torso.size == 0:
        torso = crop
    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [16], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], None, [16], [0, 256]).flatten()
    feat = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)
    norm = float(np.linalg.norm(feat)) or 1.0
    return feat / norm


def _embedding_dim() -> int:
    """Output dimension of whichever encoder is active."""
    if _try_load_osnet():
        if _MODEL_NAME.startswith("osnet"):
            return 512
        if _MODEL_NAME.startswith("resnet50"):
            return 2048
        return 512
    return 48


def compute_embedding(crop: np.ndarray) -> np.ndarray:
    """Return a unit-norm appearance embedding for a single player crop."""
    if crop is None or crop.size == 0:
        return np.zeros(_embedding_dim(), dtype=np.float32)

    if _try_load_osnet():
        try:
            feats = _OSNET_MODEL([crop])
            arr = feats.cpu().numpy().squeeze(0).astype(np.float32)
            norm = float(np.linalg.norm(arr)) or 1.0
            return arr / norm
        except Exception:
            logger.exception("OSNet inference failed — falling back to HSV")
    return _hsv_embedding(crop)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity for two unit-norm vectors. Returns 0 if dims mismatch."""
    if a.shape != b.shape:
        return 0.0
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def aggregate_embeddings(embs: list[np.ndarray]) -> np.ndarray:
    """Mean-pool then re-normalise — single representative embedding."""
    if not embs:
        return np.zeros(0, dtype=np.float32)
    stack = np.stack(embs, axis=0)
    mean = stack.mean(axis=0)
    norm = float(np.linalg.norm(mean)) or 1.0
    return (mean / norm).astype(np.float32)


def aggregate_exemplars(
    embs: list[np.ndarray],
    cap: int = EXEMPLAR_CAP,
) -> list[np.ndarray]:
    """Pick up to `cap` diverse exemplar embeddings from a candidate set.

    Uses a greedy farthest-point selection on cosine distance: start with
    the embedding closest to the centroid, then iteratively add the
    embedding furthest from those already chosen. This produces a gallery
    that covers pose / lighting variation rather than a cluster of near
    duplicates.

    Returns a list of unit-norm embeddings (caller can append more later).
    """
    if not embs:
        return []
    if len(embs) <= cap:
        return [e.astype(np.float32) for e in embs]

    centroid = aggregate_embeddings(embs)
    distances_to_centroid = [1.0 - cosine_similarity(e, centroid) for e in embs]
    seed_idx = int(np.argmin(distances_to_centroid))
    chosen = [seed_idx]

    while len(chosen) < cap:
        best_idx = -1
        best_min_sim = 2.0
        for i, e in enumerate(embs):
            if i in chosen:
                continue
            max_sim_to_chosen = max(
                cosine_similarity(e, embs[c]) for c in chosen
            )
            if max_sim_to_chosen < best_min_sim:
                best_min_sim = max_sim_to_chosen
                best_idx = i
        if best_idx == -1:
            break
        chosen.append(best_idx)

    return [embs[i].astype(np.float32) for i in chosen]


def max_similarity_to_set(
    query: np.ndarray,
    exemplars: list[np.ndarray],
) -> float:
    """Return max cosine similarity from `query` to any exemplar.

    This is the matching primitive for gallery-style ReID: a new detection
    is compared against all stored exemplars per identity, and the best
    match wins. Significantly more robust than matching against the
    mean-pooled embedding because each gallery exemplar can cover a
    different pose (shooting, defensive crouch, etc.) without averaging
    them into a blurry composite.
    """
    if query.size == 0 or not exemplars:
        return 0.0
    return max(cosine_similarity(query, e) for e in exemplars)


def update_ema(
    current: np.ndarray,
    new: np.ndarray,
    alpha: float = EMA_ALPHA,
) -> np.ndarray:
    """Exponential moving average update of a unit-norm embedding.

    `current = alpha * current + (1 - alpha) * new`, then re-normalise to
    unit length so cosine sim continues to work directly.
    """
    if current.size == 0:
        return new.astype(np.float32)
    if new.size == 0 or current.shape != new.shape:
        return current
    blended = alpha * current + (1.0 - alpha) * new
    norm = float(np.linalg.norm(blended)) or 1.0
    return (blended / norm).astype(np.float32)
