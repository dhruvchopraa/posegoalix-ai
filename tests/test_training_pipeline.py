"""End-to-end test of training, evaluation, model saving and the ML detector, on synthetic sessions."""

import json
import os
import tempfile
import unittest

import joblib

from ai.detectors import create_detector
from ai.ml_movement_detector import MLMovementDetector
from tests.synthetic import pose, write_session
from tools.train_classifiers import LATENCY_BUDGET_MS, main, select_model


class TrainingPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = cls.tmp.name
        cls.data_dir = os.path.join(root, "sessions")
        cls.model_path = os.path.join(root, "model.joblib")
        cls.reports_dir = os.path.join(root, "reports")
        for i in range(3):
            write_session(cls.data_dir, f"s{i}", seed=i)
        cls.outcome = main([
            "--data-dir", cls.data_dir,
            "--model-out", cls.model_path,
            "--reports-dir", cls.reports_dir,
            "--no-tensorflow",
        ])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_compares_scikit_learn_models_against_baseline(self):
        base = {"Logistic regression", "SVM (RBF)", "Random forest", "k-nearest neighbours"}
        expected = base | {name + " + augmentation" for name in base}
        self.assertEqual(set(self.outcome["results"]), expected)
        self.assertIn("macro_f1", self.outcome["baseline"])
        self.assertIn("Rules, tuned thresholds", self.outcome["baselines"])

    def test_scores_only_held_pose_frames(self):
        bundle = joblib.load(self.model_path)
        self.assertEqual(bundle["dataset"]["frames"], 3 * 10 * 20)
        self.assertGreater(bundle["dataset"]["raw_frames"], bundle["dataset"]["frames"])

    def test_selected_model_learns_the_synthetic_actions(self):
        best = self.outcome["results"][self.outcome["best"]]
        self.assertGreater(best["macro_f1"], 0.9)

    def test_writes_model_and_reports(self):
        bundle = joblib.load(self.model_path)
        self.assertEqual(bundle["model_name"], self.outcome["best"])
        for name in ["model_comparison.md", "metrics.json", "confusion_rules_tuned.png", "rule_thresholds.json"]:
            self.assertTrue(os.path.exists(os.path.join(self.reports_dir, name)), name)
        with open(os.path.join(self.reports_dir, "metrics.json")) as f:
            self.assertEqual(json.load(f)["selected"], self.outcome["best"])
        with open(os.path.join(self.reports_dir, "model_comparison.md")) as f:
            report = f.read()
            self.assertIn("## Why this model", report)
            self.assertIn("## Effect of augmentation", report)

    def test_ml_detector_recognises_actions_after_calibration(self):
        detector = MLMovementDetector(self.model_path)
        self.assertEqual(detector.detect_action(pose())["action"], "calibrating")
        for _ in range(30):
            detector.detect_action(pose())
        for action in ["left_save", "high_save", "low_save"]:
            for _ in range(6):
                result = detector.detect_action(pose(action))
            self.assertEqual(result["action"], action)

    def test_create_detector_uses_model_when_present(self):
        _, name = create_detector("auto", self.model_path)
        self.assertEqual(name, "ml")
        _, name = create_detector("auto", os.path.join(self.tmp.name, "missing.joblib"))
        self.assertEqual(name, "rules")
        with self.assertRaises(FileNotFoundError):
            create_detector("ml", os.path.join(self.tmp.name, "missing.joblib"))


class SelectionTests(unittest.TestCase):
    def test_prefers_fast_models(self):
        results = {
            "slow": {"macro_f1": 0.95, "latency_ms": LATENCY_BUDGET_MS * 4},
            "fast": {"macro_f1": 0.90, "latency_ms": 0.5},
        }
        self.assertEqual(select_model(results), "fast")


if __name__ == "__main__":
    unittest.main()
