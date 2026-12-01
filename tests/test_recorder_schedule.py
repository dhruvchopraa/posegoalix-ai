"""Tests for the prompt schedule that labels recorded frames."""

import unittest
from collections import Counter

from tools.record_training_data import (
    ACTION_SECONDS,
    ACTIONS,
    ONSET_SECONDS,
    READY_SECONDS,
    build_schedule,
    phase_at,
)


class RecorderScheduleTests(unittest.TestCase):
    def test_every_round_shows_every_action_once(self):
        schedule = build_schedule(rounds=3, seed=1)
        self.assertEqual(Counter(label for label, _, _ in schedule), {a: 3 for a in ACTIONS})

    def test_phases_follow_ready_onset_record(self):
        schedule = build_schedule(rounds=1, seed=1)
        label, start, end = schedule[0]
        self.assertEqual(start, READY_SECONDS)
        self.assertEqual(phase_at(schedule, 0.1), ("ready", label))
        if ONSET_SECONDS > 0:
            self.assertEqual(phase_at(schedule, start + ONSET_SECONDS / 2), ("onset", label))
        self.assertEqual(phase_at(schedule, start + ONSET_SECONDS + 0.01), ("record", label))
        self.assertAlmostEqual(end - start, ACTION_SECONDS)

    def test_done_after_last_prompt(self):
        schedule = build_schedule(rounds=1, seed=1)
        self.assertEqual(phase_at(schedule, schedule[-1][2] + 0.1), ("done", None))


if __name__ == "__main__":
    unittest.main()
