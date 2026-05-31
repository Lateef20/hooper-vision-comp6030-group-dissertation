"""Team tracking + scoring subpackage.

Two-phase team-mode pipeline:
  Phase 1 (scan)    — track players for the first ~150 frames, pick the seed
                      frame, compute ReID embeddings, hand the user a seed
                      frame to click on.
  Phase 2 (resume)  — once the user has assigned each visible player to
                      Team A / Team B / Skip, propagate the assignment to every
                      remaining track via ReID nearest-neighbour, then run the
                      full annotated pass with a team-coloured HUD + scoreboard.

Public entry point is `run_team_mode_phase_1` and `run_team_mode_phase_2`.
Everything else is internal — modules don't reach across boundaries.
"""
from __future__ import annotations

from .pipeline import (
    PHASE_1_SCAN_FRAMES,
    SeedPlayer,
    TeamModePhase1Result,
    TeamModePhase2Result,
    run_team_mode_phase_1,
    run_team_mode_phase_2,
)
from .types import GameType, TeamAssignment, TeamLabel

__all__ = [
    "GameType",
    "PHASE_1_SCAN_FRAMES",
    "SeedPlayer",
    "TeamAssignment",
    "TeamLabel",
    "TeamModePhase1Result",
    "TeamModePhase2Result",
    "run_team_mode_phase_1",
    "run_team_mode_phase_2",
]
