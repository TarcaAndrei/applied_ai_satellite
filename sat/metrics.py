"""Built-up vs everything else: the question the planning office cares about."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from sat.eurosat import CLASSES

BUILT_UP: tuple[str, ...] = ("Highway", "Industrial", "Residential")
BUILT_UP_IDX = [CLASSES.index(c) for c in BUILT_UP]


def p_built_up(proba: np.ndarray) -> np.ndarray:
    """(N, 10) class probabilities in CLASSES order -> (N,) P(Highway) + P(Industrial) + P(Residential)."""
    return np.asarray(proba)[:, BUILT_UP_IDX].sum(axis=1)


def binary_scores(y: np.ndarray, flagged: np.ndarray) -> dict:
    """Built-up precision/recall. `y` are 10-class labels, `flagged` is a boolean built-up prediction."""
    y, flagged = np.asarray(y), np.asarray(flagged, dtype=bool)
    true = np.isin(y, BUILT_UP_IDX)
    tp = int((true & flagged).sum())
    missed, false_alarms = int((true & ~flagged).sum()), int((~true & flagged).sum())
    return {
        "n_built_up": int(true.sum()), "n_other": int((~true).sum()),
        "missed": missed, "false_alarms": false_alarms,
        "recall": tp / (tp + missed) if tp + missed else float("nan"),
        "precision": tp / (tp + false_alarms) if tp + false_alarms else float("nan"),
        "missed_by_class": {c: int((~flagged & (y == i)).sum()) for c, i in zip(BUILT_UP, BUILT_UP_IDX)},
        "false_alarms_by_class": {c: int((flagged & (y == i)).sum()) for i, c in enumerate(CLASSES) if c not in BUILT_UP},
    }


def built_up_scores(y: np.ndarray, pred: np.ndarray, proba: np.ndarray,
                    thresholds: Sequence[float] = (0.2, 0.3, 0.5, 0.7)) -> dict:
    """Scores for the predicted class (is it one of BUILT_UP?) and for P(built-up) > each threshold."""
    p = p_built_up(proba)
    return {"predicted_class": binary_scores(y, np.isin(pred, BUILT_UP_IDX)),
            "thresholds": {str(t): binary_scores(y, p > t) for t in thresholds}}
