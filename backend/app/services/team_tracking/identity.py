"""Per-detection identity matching via OSNet embeddings.

Replaces brittle track-id-based team assignment. Each Player detection is
embedded and compared against the originally-seeded player exemplar
galleries — the best match (above `min_sim`) tells us which seed identity
this detection is and therefore which team they're on.

Robust to BoT-SORT ID switches: a track that gets hijacked still has its
*appearance* unchanged, so the per-detection embedding will still match
the original seed for that physical person, and the team comes out correct.

Each seed carries a gallery of N exemplar embeddings (see `aggregate_exemplars`
in reid.py). Matching uses `max(cosine_sim)` across that gallery rather than
a single mean-pool vector — handles pose variation (shooting / defensive /
running) without smearing distinctive features together.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from .reid import compute_embedding, cosine_similarity, max_similarity_to_set
from .types import TeamLabel

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IdentityMatch:
    seed_tid: int
    team:     TeamLabel
    sim:      float


# Minimum max-similarity for a match to count. Below this we return None
# and the caller treats the detection as "Unknown" (grey).
DEFAULT_MIN_SIM = 0.5

# Gallery type alias — {seed_tid: (exemplar_list, team_label)}. Built by
# `assignment.build_seed_exemplars`. Older callers may pass a {seed_tid:
# (single_embedding, team_label)} dict instead; we coerce single arrays
# to a one-element list for backward compat.
SeedGallery = dict[int, tuple[list[np.ndarray] | np.ndarray, TeamLabel]]


def _gallery_for(seeds: SeedGallery, tid: int) -> list[np.ndarray]:
    val = seeds[tid][0]
    if isinstance(val, np.ndarray):
        return [val]
    return val




def identify_with_margin(
    crop: np.ndarray,
    seed_galleries: SeedGallery,
    min_sim: float = DEFAULT_MIN_SIM,
    min_margin: float = 0.12,
) -> IdentityMatch | None:
    """Like `identify_by_embedding` but requires the best match to beat the
    best opposing-team match by at least `min_margin`. Primary defence
    against A↔B flicker — when both teams are equally plausible, return
    None (Unknown) rather than risk wrong attribution.
    """
    if crop is None or crop.size == 0 or not seed_galleries:
        return None
    emb = compute_embedding(crop)
    if emb.size == 0:
        return None

    best_by_team: dict[str, IdentityMatch] = {}
    for seed_tid, (_, seed_team) in seed_galleries.items():
        sim = max_similarity_to_set(emb, _gallery_for(seed_galleries, seed_tid))
        if sim < min_sim:
            continue
        existing = best_by_team.get(seed_team)
        if existing is None or sim > existing.sim:
            best_by_team[seed_team] = IdentityMatch(seed_tid=seed_tid, team=seed_team, sim=sim)

    if not best_by_team:
        return None

    ranked = sorted(best_by_team.values(), key=lambda m: m.sim, reverse=True)
    best = ranked[0]
    if len(ranked) == 1:
        return best

    runner_up = ranked[1]
    if best.sim - runner_up.sim < min_margin:
        return None

    return best
