import os
import warnings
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

import argparse
import time

import cv2

from ai.pose_tracker import PoseTracker
from ai.detectors import add_detector_argument, create_detector
from game.arcade_goalkeeper_mode import ArcadeGoalkeeperMode

def main():
    parser = argparse.ArgumentParser(description="Play PoseGoalix AI goalkeeper mode.")
    add_detector_argument(parser)
    args = parser.parse_args()

    movement_detector, detector_name = create_detector(args.detector, args.model)

    camera_index = args.camera
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        print(f"Error: Could not open camera {camera_index}. Try --camera 1.")
        return

    pose_tracker = PoseTracker()
    session_logger = SessionLogger(detector=detector_name)
    goalkeeper_mode = ArcadeGoalkeeperMode(total_shots=20, logger=session_logger)

    print(f"PoseGoalix AI Goalkeeper Mode started (detector: {detector_name}).")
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