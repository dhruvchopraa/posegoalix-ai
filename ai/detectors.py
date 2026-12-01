"""Choose between the rule-based and classifier-based movement detectors."""

import argparse
import os

from ai.ml_movement_detector import DEFAULT_MODEL_PATH, MLMovementDetector
from ai.movement_detector import MovementDetector

CHOICES = ("auto", "rules", "ml")


def add_detector_argument(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--detector",
        choices=CHOICES,
        default="auto",
        help="'ml' uses the trained classifier, 'rules' the calibrated thresholds; "
             "'auto' (default) uses the classifier when a trained model exists.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Path to the trained classifier.")
    add_camera_argument(parser)


def add_camera_argument(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera index (default 0). On a Mac with an iPhone nearby, Continuity Camera can take "
             "index 0; use --camera 1 for the built-in webcam.",
    )


def create_detector(choice="auto", model_path=DEFAULT_MODEL_PATH):
    """Return (detector, name) where name is 'rules' or 'ml'."""
    if choice not in CHOICES:
        raise ValueError(f"Unknown detector: {choice}")

    if choice == "rules" or (choice == "auto" and not os.path.exists(model_path)):
        return MovementDetector(), "rules"

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"No trained model at {model_path}. Record data with tools.record_training_data "
            "and train with tools.train_classifiers, or run with --detector rules."
        )
    return MLMovementDetector(model_path), "ml"
