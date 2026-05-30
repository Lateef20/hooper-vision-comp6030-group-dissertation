"""Per-class confidence thresholds for the 5-class detection model.


Set for the active model (`5class_model.pt`, v1, mAP50 0.641).
Per-class mAP50 from `results/BoxPR_curve.png`:

  Ball                : 0.971
  Ball in Basket (BIB): 0.803
  Player              : 0.990
  Basket              : 0.992
  Player Shooting (PS): 0.702
  All classes         : 0.892

"""
from __future__ import annotations

# Class IDs (5-class schema, fixed across all v* models)
BALL_CLS:   int = 0
BIB_CLS:    int = 1
PLAYER_CLS: int = 2
BASKET_CLS: int = 3
SHOOT_CLS:  int = 4


CONF: dict[int, float] = {
    BALL_CLS:   0.05,
    BIB_CLS:    0.07,
    PLAYER_CLS: 0.05,
    BASKET_CLS: 0.15,
    SHOOT_CLS:  0.10,
}

MIN_DRAW_CONF: float = 0.10


SAHI_BALL_SLICE_HEIGHT: int   = 320
SAHI_BALL_SLICE_WIDTH:  int   = 320
SAHI_BALL_OVERLAP:      float = 0.20
SAHI_BALL_CONF:         float = 0.20


def conf_for(class_id: int, default: float = 0.30) -> float:
    """Lookup the confidence threshold for a class id. Falls back to
    `default` for any unknown id (defensive — should never trigger with
    the 5-class model)."""
    return CONF.get(class_id, default)
