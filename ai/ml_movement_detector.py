"""Movement detector backed by the trained classifier.

It has the same interface as the rule-based ``MovementDetector``:
``detect_action(landmarks)`` returns a dict with ``action``, ``status`` and
``confidence``, so the game can use either detector.

Per-frame predictions flicker, so the detector averages class probabilities
over the last few frames and reports ``idle`` when the best class is not
confident enough.
"""

from collections import deque

import joblib
import numpy as np

from ai.pose_features import PoseFeatureBuilder, feature_names

DEFAULT_MODEL_PATH = "models/movement_classifier.joblib"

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


class MLMovementDetector:
    def __init__(self, model_path=DEFAULT_MODEL_PATH, smoothing_frames=4, min_confidence=0.55,
                 bundle=None):
        bundle = bundle if bundle is not None else joblib.load(model_path)
        if bundle["feature_names"] != feature_names():
            raise ValueError("Model was trained on different features; retrain with tools.train_classifiers.")

        self.model = bundle["model"]
        self.model_name = bundle.get("model_name", type(self.model).__name__)
        self.classes = list(self.model.classes_)
        self.min_confidence = min_confidence
        self.features = PoseFeatureBuilder()
        self._recent = deque(maxlen=smoothing_frames)

    def detect_action(self, landmarks):
        built = self.features.update(landmarks)
        if built["status"] != "ready":
            self._recent.clear()
            return {"action": built["status"], "status": STATUS_TEXT[built["status"]], "confidence": 0.0}

        probabilities = self.model.predict_proba(built["features"].reshape(1, -1))[0]
        self._recent.append(probabilities)
        averaged = np.mean(self._recent, axis=0)

        best = int(np.argmax(averaged))
        action, confidence = self.classes[best], float(averaged[best])
        if confidence < self.min_confidence:
            action = "idle"

        return {"action": action, "status": ACTION_TEXT.get(action, action), "confidence": confidence}
