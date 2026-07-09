import os
import warnings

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


def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    pose_tracker = PoseTracker()
    movement_detector = MovementDetector()

    print("PoseGoalix AI started. Press 'q' to quit.")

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

        cv2.putText(
            frame,
            f"Landmarks: {len(landmarks)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        cv2.putText(
            frame,
            f"Action: {action}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )

        cv2.putText(
            frame,
            f"Status: {status}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        cv2.imshow("PoseGoalix AI - Movement Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    pose_tracker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()