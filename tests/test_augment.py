"""Tests for training-data augmentation."""

import unittest

import numpy as np

from ai.augment import augment, mirror
from ai.pose_features import PoseFeatureBuilder, feature_names
from tests.synthetic import pose

NAMES = feature_names()


def features(action):
    builder = PoseFeatureBuilder()
    for _ in range(builder.calibration_frames):
        builder.update(pose("idle"))
    for _ in range(6):
        result = builder.update(pose(action))
    return result["features"].reshape(1, -1)


class AugmentTests(unittest.TestCase):
    def test_mirroring_twice_is_identity(self):
        X = np.random.default_rng(0).normal(size=(4, len(NAMES))).astype(np.float32)
        y = np.array(["left_save", "right_save", "high_save", "idle"], dtype=object)
        X2, y2 = mirror(*mirror(X, y, NAMES), NAMES)
        np.testing.assert_allclose(X2, X, atol=1e-6)
        self.assertEqual(list(y2), list(y))

    def test_mirrored_left_save_looks_like_right_save(self):
        X_mirrored, y_mirrored = mirror(features("left_save"), np.array(["left_save"]), NAMES)
        self.assertEqual(y_mirrored[0], "right_save")
        np.testing.assert_allclose(X_mirrored, features("right_save"), atol=0.05)

    def test_symmetric_actions_keep_their_label(self):
        _, y_mirrored = mirror(features("high_save"), np.array(["high_save"]), NAMES)
        self.assertEqual(y_mirrored[0], "high_save")

    def test_augment_adds_mirrored_and_jittered_copies(self):
        X = features("left_save")
        X_aug, y_aug = augment(X, np.array(["left_save"]), NAMES, jitter_copies=1)
        self.assertEqual(len(X_aug), 4)
        self.assertEqual(sorted(y_aug), ["left_save", "left_save", "right_save", "right_save"])


if __name__ == "__main__":
    unittest.main()
