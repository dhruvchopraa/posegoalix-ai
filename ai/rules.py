"""Rule-based movement classification on normalised pose features.

The rules use the same torso-relative features as the classifier
(ai/pose_features.py), so they do not depend on where the player stands or
how far they are from the camera. Thresholds are in torso lengths.

Rules are checked in order: high, then left/right, then low, else idle.
Checking left and right before low matters: a player's relaxed wrists sit at
about hip height, so a loose "wrists low" rule would otherwise swallow every
sideways save.
"""

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np


@dataclass(frozen=True)
class RuleThresholds:
    high: float = 0.30       # wrist above the shoulder line, in torso lengths
    reach: float = 0.30      # wrist beyond the shoulder, sideways
    move: float = 0.15       # body centre shifted sideways from neutral
    wrist_low: float = 0.15  # wrist below the hips
    body_low: float = 0.05   # body centre dropped from neutral

    def as_dict(self):
        return asdict(self)


# Defaults come from the threshold search below run on all recorded sessions
# (reports/rule_thresholds.json). For the comparison with the classifiers the
# search is repeated inside every cross-validation fold instead, so the rules
# are never scored on data they were tuned on.
DEFAULT_THRESHOLDS = RuleThresholds()

SEARCH_GRID = {
    "high": [0.0, 0.15, 0.30, 0.45],
    "reach": [0.20, 0.30, 0.40, 0.50],
    "move": [0.15, 0.25, 0.35],
    "wrist_low": [0.15, 0.25, 0.35, 0.50],
    "body_low": [0.05, 0.10, 0.15, 0.25],
}


def classify(X, names, thresholds=DEFAULT_THRESHOLDS):
    """Classify feature rows (2D array) into action labels."""
    X = np.atleast_2d(X)
    col = {name: X[:, names.index(name)] for name in
           ["wrist_high", "wrist_low", "reach_left", "reach_right", "shift_x", "shift_y"]}
    t = thresholds

    high = col["wrist_high"] > t.high
    left = (col["reach_left"] > t.reach) | (col["shift_x"] < -t.move)
    right = (col["reach_right"] > t.reach) | (col["shift_x"] > t.move)
    low = (col["wrist_low"] > t.wrist_low) | (col["shift_y"] > t.body_low)

    labels = np.full(len(X), "idle", dtype=object)
    labels[low] = "low_save"
    # When both sides fire, take the stronger one.
    side_left = left & (~right | (col["reach_left"] - col["shift_x"] >= col["reach_right"] + col["shift_x"]))
    labels[right & ~side_left] = "right_save"
    labels[side_left] = "left_save"
    labels[high] = "high_save"
    return labels


def tune(X, y, names, score_fn):
    """Grid-search thresholds that maximise score_fn(y_true, y_pred)."""
    best, best_score = DEFAULT_THRESHOLDS, -1.0
    keys = list(SEARCH_GRID)
    for values in product(*(SEARCH_GRID[k] for k in keys)):
        candidate = RuleThresholds(**dict(zip(keys, values)))
        result = score_fn(y, classify(X, names, candidate))
        if result > best_score:
            best, best_score = candidate, result
    return best
