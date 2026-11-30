"""Tests for per-shot CSV logging."""

import csv
import os
import tempfile
import unittest

from game.session_logger import SessionLogger


class SessionLoggerTests(unittest.TestCase):
    def test_writes_header_and_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = os.getcwd()
            os.chdir(tmp)
            try:
                logger = SessionLogger()
                logger.log_shot({"shot_number": 1, "result": "save", "reaction_time": 0.7})
                with open(logger.get_file_path(), newline="") as f:
                    rows = list(csv.DictReader(f))
            finally:
                os.chdir(cwd)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["result"], "save")
        self.assertEqual(rows[0]["difficulty"], "")


if __name__ == "__main__":
    unittest.main()
