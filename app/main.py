import os
import warnings
from game import session_logger
from game.session_logger import SessionLogger

# Suppress TensorFlow Lite / MediaPipe internal logs
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"
os.environ["ABSL_CPP_MIN_LOG_LEVEL"] = "3"

warnings.filterwarnings("ignore")

try:
    from absl import logging as absl_logging

    absl_logging.set_verbosity(absl_logging.ERROR)
except Exception:
    pass

import time
import cv2

from ai.pose_tracker import PoseTracker
from ai.movement_detector import MovementDetector
from game.arcade_goalkeeper_mode import ArcadeGoalkeeperMode

def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    pose_tracker = PoseTracker()
    movement_detector = MovementDetector()
    session_logger = SessionLogger()
    goalkeeper_mode = ArcadeGoalkeeperMode(total_shots=20, logger=session_logger)

    print("PoseGoalix AI Goalkeeper Mode started.")
    print(f"Session data will be saved to: {session_logger.get_file_path()}")
    print("Press 'q' to quit.")
    print("Press 'r' to restart after game over.")

    start_time = time.time()

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Error: Could not read frame.")
            break

        frame = cv2.flip(frame, 1)

        timestamp_ms = int((time.time() - start_time) * 1000)

        result = pose_tracker.process_frame(frame, timestamp_ms)
        landmarks = pose_tracker.get_landmarks(frame, result)
        frame = pose_tracker.draw_landmarks(frame, landmarks)

        movement_result = movement_detector.detect_action(landmarks)
        action = movement_result["action"]
        status = movement_result["status"]

        confidence = movement_result.get("confidence", 0.0)
        frame = goalkeeper_mode.update(frame, action, status, confidence)

        cv2.imshow("PoseGoalix AI - Arcade Goalkeeper Mode", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord("r"):
            goalkeeper_mode.reset()

    pose_tracker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()