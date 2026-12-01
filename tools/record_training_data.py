"""Record labelled movement data for training the classifier.

The screen prompts one action at a time (LEFT, RIGHT, HIGH, LOW or STAY
STILL). Every frame during a prompt is saved with that action as its label,
so the player never has to touch the keyboard mid-movement. The rule-based
detector runs on the same frames and its prediction is stored alongside, so
the classifier and the rules can later be scored on exactly the same data.

Usage:
    python -m tools.record_training_data            # 8 rounds, about 2 minutes
    python -m tools.record_training_data --rounds 10

Each run writes one file to data/ml/sessions/. Record several sessions,
ideally with different clothes, lighting and distance from the camera, so the
model generalises.
"""

import argparse
import csv
import os
import random
import time
import warnings
from datetime import datetime

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"
warnings.filterwarnings("ignore")

ACTIONS = ["left_save", "right_save", "high_save", "low_save", "idle"]
PROMPT_TEXT = {
    "left_save": "SAVE LEFT",
    "right_save": "SAVE RIGHT",
    "high_save": "SAVE HIGH",
    "low_save": "SAVE LOW",
    "idle": "STAY STILL",
}

READY_SECONDS = 1.5   # return to neutral between prompts; not recorded
ACTION_SECONDS = 2.2  # prompt shown and recorded; players take about 1 s to reach the pose
ONSET_SECONDS = 0.0   # every prompt frame is saved with its prompt_t; training picks the held part

OUTPUT_DIR = os.path.join("data", "ml", "sessions")


def build_schedule(rounds, seed=None):
    """Return a list of (label, start, end) recording windows.

    Each round shows every action once in random order. Times are seconds
    from the start of recording, after calibration.
    """
    rng = random.Random(seed)
    schedule = []
    t = 0.0
    for _ in range(rounds):
        order = ACTIONS[:]
        rng.shuffle(order)
        for label in order:
            t += READY_SECONDS
            schedule.append((label, t, t + ACTION_SECONDS))
            t += ACTION_SECONDS
    return schedule


def phase_at(schedule, t):
    """Return (phase, label) at time t.

    phase is "ready" between prompts, "onset" in the first ONSET_SECONDS of a
    prompt (shown but not recorded; zero by default), "record" for the rest of
    a prompt and "done" after the last one.
    """
    for label, start, end in schedule:
        if t < start:
            return "ready", label
        if t < end:
            return ("onset" if t < start + ONSET_SECONDS else "record"), label
    return "done", None


def main():
    import cv2

    from ai.detectors import add_camera_argument
    from ai.movement_detector import MovementDetector
    from ai.pose_features import PoseFeatureBuilder, feature_names
    from ai.pose_tracker import PoseTracker

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=8)
    add_camera_argument(parser)
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Error: Could not open camera {args.camera}. Try --camera 1.")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(OUTPUT_DIR, f"session_{session_id}.csv")

    tracker = PoseTracker()
    rules = MovementDetector()
    builder = PoseFeatureBuilder()
    schedule = build_schedule(args.rounds)
    names = feature_names()

    print(f"Recording {len(schedule)} prompts to {output_path}")
    print("Stand back so your shoulders, hips and wrists are visible. Press 'q' to stop early.")

    start_clock = time.time()
    record_start = None
    frame_index = 0
    saved = 0

    with open(output_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["session_id", "frame_index", "t", "prompt_t", "label", "rule_action"] + names)

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame.")
                break

            frame = cv2.flip(frame, 1)
            result = tracker.process_frame(frame, int((time.time() - start_clock) * 1000))
            landmarks = tracker.get_landmarks(frame, result)
            frame = tracker.draw_landmarks(frame, landmarks)

            rule_action = rules.detect_action(landmarks)["action"]
            built = builder.update(landmarks)

            if built["status"] == "ready" and record_start is None:
                record_start = time.time()

            if record_start is None:
                message, colour = {
                    "no_player": ("Step into view", (0, 0, 255)),
                    "incomplete_pose": ("Show shoulders, hips and wrists", (0, 165, 255)),
                }.get(built["status"], ("Calibrating: stand still", (0, 255, 255)))
            else:
                t = time.time() - record_start
                phase, label = phase_at(schedule, t)
                prompt_start = next((start for lbl, start, end in schedule if start <= t < end), t)
                if phase == "done":
                    break
                if phase == "ready":
                    message, colour = "Back to neutral...", (200, 200, 200)
                else:
                    message, colour = PROMPT_TEXT[label], (0, 255, 0)
                    if phase == "record" and built["status"] == "ready":
                        writer.writerow(
                            [session_id, frame_index, round(t, 3), round(t - prompt_start, 3), label, rule_action]
                            + [round(float(v), 5) for v in built["features"]]
                        )
                        saved += 1

            cv2.putText(frame, message, (40, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.6, colour, 4, cv2.LINE_AA)
            cv2.putText(frame, f"Frames saved: {saved}", (40, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("PoseGoalix AI - Record Training Data", frame)
            frame_index += 1

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    tracker.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {saved} labelled frames to {output_path}")


if __name__ == "__main__":
    main()
