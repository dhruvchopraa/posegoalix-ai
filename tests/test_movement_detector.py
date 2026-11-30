"""Tests for the rule-based movement detector, using synthetic pose landmarks.

Coordinates follow MediaPipe's normalised convention: x grows to the right,
y grows downward, both in the range 0 to 1.
"""

import unittest

from ai.movement_detector import MovementDetector


def make_pose(shift_x=0.0, shift_y=0.0, wrists=None):
    """Build a standing pose; optionally shift the body or move the wrists."""
    points = {
        11: (0.45, 0.35),  # left shoulder
        12: (0.55, 0.35),  # right shoulder
        23: (0.46, 0.60),  # left hip
        24: (0.54, 0.60),  # right hip
        15: (0.44, 0.50),  # left wrist, relaxed at waist height
        16: (0.56, 0.50),  # right wrist
    }
    if wrists:
        points.update(wrists)

    landmarks = []
    for landmark_id, (x, y) in points.items():
        if landmark_id in (15, 16) and wrists and landmark_id in wrists:
            landmarks.append({"id": landmark_id, "x": x, "y": y})
        else:
            landmarks.append({"id": landmark_id, "x": x + shift_x, "y": y + shift_y})
    return landmarks


def calibrated_detector():
    detector = MovementDetector()
    for _ in range(detector.calibration_frames):
        detector.detect_action(make_pose())
    return detector


class MovementDetectorTests(unittest.TestCase):
    def test_no_landmarks_means_no_player(self):
        self.assertEqual(MovementDetector().detect_action([])["action"], "no_player")

    def test_missing_joints_means_incomplete_pose(self):
        pose = [lm for lm in make_pose() if lm["id"] != 24]
        self.assertEqual(MovementDetector().detect_action(pose)["action"], "incomplete_pose")

    def test_calibrates_before_detecting(self):
        detector = MovementDetector()
        result = detector.detect_action(make_pose())
        self.assertEqual(result["action"], "calibrating")
        self.assertIsNone(detector.neutral_center_x)

    def test_neutral_stance_is_idle_after_calibration(self):
        self.assertEqual(calibrated_detector().detect_action(make_pose())["action"], "idle")

    def test_body_shift_left_and_right(self):
        detector = calibrated_detector()
        self.assertEqual(detector.detect_action(make_pose(shift_x=-0.15))["action"], "left_save")
        self.assertEqual(detector.detect_action(make_pose(shift_x=0.15))["action"], "right_save")

    def test_hands_above_shoulders_is_high_save(self):
        pose = make_pose(wrists={15: (0.44, 0.20), 16: (0.56, 0.20)})
        self.assertEqual(calibrated_detector().detect_action(pose)["action"], "high_save")

    def test_crouch_is_low_save(self):
        self.assertEqual(calibrated_detector().detect_action(make_pose(shift_y=0.10))["action"], "low_save")

    def test_reaching_sideways_is_detected_without_moving_body(self):
        pose = make_pose(wrists={15: (0.30, 0.45), 16: (0.56, 0.50)})
        self.assertEqual(calibrated_detector().detect_action(pose)["action"], "left_save")


if __name__ == "__main__":
    unittest.main()
