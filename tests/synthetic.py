"""Synthetic pose data for tests, so the ML pipeline can be exercised without a webcam."""

import csv
import os
import random

from ai.movement_detector import MovementDetector
from ai.pose_features import PoseFeatureBuilder, feature_names

REACTION_FRAMES = 30  # 1 s at 30 fps

BASE = {
    0: (0.50, 0.25),   # nose
    11: (0.45, 0.35),  # shoulders
    12: (0.55, 0.35),
    13: (0.43, 0.48),  # elbows
    14: (0.57, 0.48),
    15: (0.44, 0.63),  # wrists hang relaxed, just below the hips
    16: (0.56, 0.63),
    23: (0.46, 0.60),  # hips
    24: (0.54, 0.60),
    25: (0.46, 0.75),  # knees
    26: (0.54, 0.75),
}


def pose(action="idle", offset=(0.0, 0.0), scale=1.0, jitter=0.0, rng=None):
    """Landmarks for one frame of an action, around a body positioned at offset."""
    rng = rng or random.Random(0)
    points = dict(BASE)
    if action == "left_save":
        points = {k: (x - 0.15, y) for k, (x, y) in points.items()}
        points[15] = (0.22, 0.42)
    elif action == "right_save":
        points = {k: (x + 0.15, y) for k, (x, y) in points.items()}
        points[16] = (0.78, 0.42)
    elif action == "high_save":
        points[13], points[14] = (0.44, 0.27), (0.56, 0.27)
        points[15], points[16] = (0.44, 0.18), (0.56, 0.18)
    elif action == "low_save":
        points = {k: (x, y + 0.10) for k, (x, y) in points.items()}
        points[15], points[16] = (0.44, 0.74), (0.56, 0.74)

    landmarks = []
    for landmark_id, (x, y) in points.items():
        x = 0.5 + (x - 0.5) * scale + offset[0] + rng.gauss(0, jitter)
        y = 0.5 + (y - 0.5) * scale + offset[1] + rng.gauss(0, jitter)
        landmarks.append({"id": landmark_id, "x": x, "y": y})
    return landmarks


def write_session(directory, session_id, frames_per_action=40, seed=0):
    """Write a recorder-format CSV built from synthetic frames, like a real session."""
    rng = random.Random(seed)
    offset = (rng.uniform(-0.05, 0.05), rng.uniform(-0.03, 0.03))
    scale = rng.uniform(0.9, 1.1)
    builder, rules = PoseFeatureBuilder(), MovementDetector()

    for _ in range(builder.calibration_frames):
        frame = pose("idle", offset, scale, 0.003, rng)
        builder.update(frame)
        rules.detect_action(frame)

    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"session_{session_id}.csv")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["session_id", "frame_index", "t", "prompt_t", "label", "rule_action"]
                        + feature_names())
        index = 0
        for action in ["left_save", "right_save", "high_save", "low_save", "idle"] * 2:
            # Like a real player: still neutral for the first moments of each prompt.
            for k in range(REACTION_FRAMES + frames_per_action // 2):
                prompt_t = k / 30
                shown = action if k >= REACTION_FRAMES else "idle"
                frame = pose(shown, offset, scale, 0.01, rng)
                built = builder.update(frame)
                rule_action = rules.detect_action(frame)["action"]
                writer.writerow([session_id, index, index / 30, round(prompt_t, 3), action, rule_action]
                                + [float(v) for v in built["features"]])
                index += 1
    return path
