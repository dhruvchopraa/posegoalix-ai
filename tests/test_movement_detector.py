"""Tests for the rule-based movement detector, using synthetic pose landmarks.

The neutral pose has the wrists hanging relaxed just below the hips, as real
players stand; an earlier version of the rules read that as a low save.
"""

import unittest

from ai.movement_detector import MovementDetector
from tests.synthetic import pose


def calibrated_detector():
    detector = MovementDetector()
    for _ in range(detector.calibration_frames):
        detector.detect_action(pose("idle"))
    return detector


class MovementDetectorTests(unittest.TestCase):
    def test_no_landmarks_means_no_player(self):
        self.assertEqual(MovementDetector().detect_action([])["action"], "no_player")

    def test_missing_joints_means_incomplete_pose(self):
        partial = [lm for lm in pose() if lm["id"] != 24]
        self.assertEqual(MovementDetector().detect_action(partial)["action"], "incomplete_pose")

    def test_calibrates_before_detecting(self):
        self.assertEqual(MovementDetector().detect_action(pose())["action"], "calibrating")

    def test_relaxed_stance_is_idle_not_low(self):
        self.assertEqual(calibrated_detector().detect_action(pose("idle"))["action"], "idle")

    def test_detects_each_save(self):
        for action in ["left_save", "right_save", "high_save", "low_save"]:
            detector = calibrated_detector()
            self.assertEqual(detector.detect_action(pose(action))["action"], action, action)

    def test_works_wherever_the_player_stands(self):
        detector = MovementDetector()
        for _ in range(detector.calibration_frames):
            detector.detect_action(pose("idle", offset=(0.15, 0.05), scale=0.8))
        result = detector.detect_action(pose("high_save", offset=(0.15, 0.05), scale=0.8))
        self.assertEqual(result["action"], "high_save")


if __name__ == "__main__":
    unittest.main()
