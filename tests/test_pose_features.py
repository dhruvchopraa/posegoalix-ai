"""Tests for the normalised pose features used by the classifier."""

import unittest

import numpy as np

from ai.pose_features import PoseFeatureBuilder, feature_names
from tests.synthetic import pose

N_SHAPE = 18  # 9 joints x (x, y)


def calibrated(offset=(0.0, 0.0), scale=1.0):
    builder = PoseFeatureBuilder()
    for _ in range(builder.calibration_frames):
        builder.update(pose("idle", offset, scale))
    return builder


class PoseFeatureTests(unittest.TestCase):
    def test_statuses_before_ready(self):
        builder = PoseFeatureBuilder()
        self.assertEqual(builder.update([])["status"], "no_player")
        partial = [lm for lm in pose() if lm["id"] != 23]
        self.assertEqual(builder.update(partial)["status"], "incomplete_pose")
        self.assertEqual(builder.update(pose())["status"], "calibrating")

    def test_feature_vector_matches_names(self):
        result = calibrated().update(pose())
        self.assertEqual(result["status"], "ready")
        self.assertEqual(len(result["features"]), len(feature_names()))

    def test_shape_features_ignore_position_and_distance(self):
        near = calibrated().update(pose("high_save"))["features"]
        far = calibrated((0.1, 0.05), 0.7).update(pose("high_save", (0.1, 0.05), 0.7))["features"]
        np.testing.assert_allclose(near[:N_SHAPE], far[:N_SHAPE], atol=1e-5)

    def test_shift_measures_movement_from_neutral(self):
        names = feature_names()
        builder = calibrated()
        still = builder.update(pose("idle"))["features"]
        moved = builder.update(pose("left_save"))["features"]
        self.assertAlmostEqual(still[names.index("shift_x")], 0.0, places=5)
        self.assertLess(moved[names.index("shift_x")], -0.5)

    def test_velocity_is_zero_when_still(self):
        names = feature_names()
        builder = calibrated()
        for _ in range(6):
            features = builder.update(pose("idle"))["features"]
        self.assertAlmostEqual(features[names.index("vel_center_x")], 0.0, places=6)


if __name__ == "__main__":
    unittest.main()


class CalibrationTests(unittest.TestCase):
    def test_walking_back_restarts_calibration(self):
        builder = PoseFeatureBuilder()
        for step in range(20):  # approaching the laptop's view while walking back
            builder.update(pose("idle", scale=1.4 - step * 0.03))
        self.assertFalse(builder.calibrated)
        for _ in range(builder.calibration_frames):
            builder.update(pose("idle", scale=0.8))
        self.assertTrue(builder.calibrated)
        self.assertAlmostEqual(builder.neutral_torso, 0.25 * 0.8, places=3)

    def test_recalibrates_after_moving_much_further_away(self):
        builder = calibrated()
        for _ in range(25):
            builder.update(pose("idle", scale=0.5))
        self.assertFalse(builder.calibrated)
