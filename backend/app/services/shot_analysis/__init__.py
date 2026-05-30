"""Shot analysis package — public re-exports.

Layout:
  types.py     — constants, dataclasses, TypedDicts, AnalysisCancelled
  pose.py      — pose pass, shooter selection, geometry helpers, timing
  metrics.py   — per-metric calculations + arc fit + cross-shot consistency
  render.py    — RenderScale, draw helpers, per-metric annotations, frame extraction
  pipeline.py  — analyse_shot orchestrator (Pass 1 + pose pass + Pass 2)
"""
from .pipeline import analyse_shot
from .types import (
    AnalysisCancelled,
    AnalysisResult,
    MetricResult,
    ShootingSummary,
    ShotStats,
)

__all__ = [
    "analyse_shot",
    "AnalysisCancelled",
    "AnalysisResult",
    "MetricResult",
    "ShootingSummary",
    "ShotStats",
]
