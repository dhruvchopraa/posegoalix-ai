"""Tests for scoring, difficulty and save rules in the arcade goalkeeper mode."""

import unittest
from unittest import mock

import numpy as np

from game.arcade_goalkeeper_mode import ArcadeGoalkeeperMode

FRAME = np.zeros((480, 640, 3), dtype=np.uint8)


class RecordingLogger:
    def __init__(self):
        self.rows = []

    def log_shot(self, data):
        self.rows.append(data)


class GoalkeeperModeTests(unittest.TestCase):
    def setUp(self):
        self.logger = RecordingLogger()
        self.game = ArcadeGoalkeeperMode(total_shots=20, logger=self.logger)

    def _start_shot(self, required_action):
        shot = next(s for s in self.game.shot_types if s["required_action"] == required_action)
        with mock.patch("game.arcade_goalkeeper_mode.random.choice", return_value=shot):
            self.game.update(FRAME, "idle", "Waiting for movement")

    def test_difficulty_progresses_with_attempts(self):
        for attempts, level, duration in [(0, "Beginner", 1.8), (7, "Intermediate", 1.4), (14, "Advanced", 1.1)]:
            self.game.attempts = attempts
            self.game._update_difficulty()
            self.assertEqual(self.game.difficulty, level)
            self.assertEqual(self.game.shot_duration, duration)

    def test_faster_reactions_score_more(self):
        self.assertGreater(self.game._calculate_points(0.4), self.game._calculate_points(0.8))
        self.assertGreater(self.game._calculate_points(0.8), self.game._calculate_points(1.2))

    def test_matching_action_after_moving_is_a_save(self):
        self._start_shot("left_save")
        self.game.update(FRAME, "left_save", "Left save detected")
        self.assertEqual(self.game.saves, 1)
        self.assertEqual(self.logger.rows[-1]["result"], "save")

    def test_holding_pose_before_shot_does_not_count(self):
        shot = next(s for s in self.game.shot_types if s["required_action"] == "high_save")
        with mock.patch("game.arcade_goalkeeper_mode.random.choice", return_value=shot):
            self.game.update(FRAME, "high_save", "High save detected")
        self.game.update(FRAME, "high_save", "High save detected")
        self.assertEqual(self.game.saves, 0)

        self.game.update(FRAME, "idle", "Waiting for movement")
        self.game.update(FRAME, "high_save", "High save detected")
        self.assertEqual(self.game.saves, 1)

    def test_timeout_is_a_miss_and_resets_streak(self):
        self.game.streak = 3
        self._start_shot("right_save")
        self.game.shot_start_time -= self.game.shot_duration + 0.1
        self.game.update(FRAME, "idle", "Waiting for movement")
        self.assertEqual(self.logger.rows[-1]["result"], "miss")
        self.assertEqual(self.game.streak, 0)

    def _finish_feedback(self):
        self.game.feedback_start_time -= self.game.feedback_duration + 0.1
        self.game.update(FRAME, "idle", "Waiting for movement")

    def test_next_shot_waits_for_return_to_neutral(self):
        self._start_shot("left_save")
        self.game.update(FRAME, "left_save", "Left save detected")
        self._finish_feedback()
        self.assertEqual(self.game.phase, "reset")

        for _ in range(10):
            self.game.update(FRAME, "left_save", "Left save detected")
        self.assertEqual(self.game.phase, "reset")

        for _ in range(self.game.idle_frames_needed):
            self.game.update(FRAME, "idle", "Waiting for movement")
        self.assertEqual(self.game.phase, "ready")

    def test_reset_times_out_so_the_game_never_stalls(self):
        self._start_shot("left_save")
        self.game.update(FRAME, "left_save", "Left save detected")
        self._finish_feedback()
        self.game.reset_start_time -= self.game.reset_timeout + 0.1
        self.game.update(FRAME, "left_save", "Left save detected")
        self.assertEqual(self.game.phase, "ready")

    def test_blocked_states_pause_the_game(self):
        self.game.update(FRAME, "no_player", "No player detected")
        self.assertEqual(self.game.phase, "ready")
        self.assertEqual(self.game.attempts, 0)


if __name__ == "__main__":
    unittest.main()
