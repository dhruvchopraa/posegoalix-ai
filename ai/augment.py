"""Data augmentation for pose feature vectors.

Augmentation is applied only to training data inside each cross-validation
fold; test folds are always untouched real recordings, so reported scores
measure performance on real movement.

Two transformations:

* Mirroring: flipping a pose horizontally swaps the player's left and right
  sides, so a left save becomes a right save. Joint x-offsets, sideways
  displacement and sideways velocity change sign, left/right joints swap,
  and the left_save/right_save labels swap.
* Jitter: small Gaussian noise on every feature, similar to the frame-to-frame
  wobble of pose tracking.
"""

import numpy as np

LABEL_MIRROR = {"left_save": "right_save", "right_save": "left_save"}


def _mirror_plan(names):
    """Return (permutation, sign) arrays that mirror a feature vector."""
    index = {name: i for i, name in enumerate(names)}
    permutation = np.arange(len(names))
    sign = np.ones(len(names), dtype=np.float32)

    def swap(a, b):
        permutation[index[a]], permutation[index[b]] = index[b], index[a]

    for name in names:
        if name.startswith("l_") and name.endswith(("_rel_x", "_rel_y")):
            swap(name, "r_" + name[2:])
    swap("reach_left", "reach_right")
    swap("vel_l_wrist_x", "vel_r_wrist_x")
    swap("vel_l_wrist_y", "vel_r_wrist_y")

    for name in names:
        if name.endswith("_rel_x") or name in ("shift_x", "vel_center_x", "vel_l_wrist_x", "vel_r_wrist_x"):
            sign[index[name]] = -1.0
    return permutation, sign


def mirror(X, y, names):
    permutation, sign = _mirror_plan(names)
    X_mirrored = X[:, permutation] * sign
    y_mirrored = np.array([LABEL_MIRROR.get(label, label) for label in y], dtype=object)
    return X_mirrored.astype(X.dtype), y_mirrored


def jitter(X, rng, noise=0.02):
    return (X + rng.normal(0.0, noise, size=X.shape)).astype(X.dtype)


def augment(X, y, names, seed=42, jitter_copies=1, noise=0.02):
    """Return the original data plus mirrored and jittered copies."""
    rng = np.random.default_rng(seed)
    X_mirrored, y_mirrored = mirror(X, y, names)
    parts_X, parts_y = [X, X_mirrored], [np.asarray(y, dtype=object), y_mirrored]
    base_X, base_y = np.vstack(parts_X), np.concatenate(parts_y)
    for _ in range(jitter_copies):
        parts_X.append(jitter(base_X, rng, noise))
        parts_y.append(base_y)
    return np.vstack(parts_X), np.concatenate(parts_y)
