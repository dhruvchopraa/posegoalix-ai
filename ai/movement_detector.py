"""Rule-based movement detector (the baseline the classifier is compared against).

It calibrates on a steady neutral stance, turns each frame into the same
torso-relative features the classifier uses, and applies the threshold rules
in ai/rules.py.
"""

from ai.pose_features import PoseFeatureBuilder, feature_names
from ai.rules import DEFAULT_THRESHOLDS, classify

STATUS_TEXT = {
    "no_player": "No player detected",
    "incomplete_pose": "Full body not visible",
    "calibrating": "Stand still for calibration",
}

ACTION_TEXT = {
    "left_save": "Left save detected",
    "right_save": "Right save detected",
    "high_save": "High save detected",
    "low_save": "Low save detected",
    "idle": "Waiting for movement",
}

CONFIDENCE = {"high_save": 0.9, "left_save": 0.85, "right_save": 0.85, "low_save": 0.85, "idle": 0.6}


class MovementDetector:
    def __init__(self, thresholds=DEFAULT_THRESHOLDS):
        self.thresholds = thresholds
        self.features = PoseFeatureBuilder()
        self.names = feature_names()

    @property
    def calibration_frames(self):
        return self.features.calibration_frames

    def detect_action(self, landmarks):
        built = self.features.update(landmarks)
        if built["status"] != "ready":
            status = built["status"]
            return {"action": status, "status": STATUS_TEXT[status], "confidence": 0.0}

        action = classify(built["features"], self.names, self.thresholds)[0]
        return {"action": action, "status": ACTION_TEXT[action], "confidence": CONFIDENCE[action]}
