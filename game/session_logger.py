import csv
import os
from datetime import datetime


class SessionLogger:
    def __init__(self, detector="rules"):
        self.detector = detector
        os.makedirs("data/sessions", exist_ok=True)

        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.file_path = f"data/sessions/session_{self.session_id}.csv"

        self.fieldnames = [
            "timestamp",
            "shot_number",
            "shot_name",
            "required_action",
            "player_action",
            "result",
            "reaction_time",
            "points",
            "streak",
            "score",
            "difficulty",
            "detector",
        ]

        with open(self.file_path, mode="w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=self.fieldnames)
            writer.writeheader()

    def log_shot(self, data):
        row = {field: data.get(field, "") for field in self.fieldnames}
        row["detector"] = self.detector

        with open(self.file_path, mode="a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=self.fieldnames)
            writer.writerow(row)

    def get_file_path(self):
        return self.file_path