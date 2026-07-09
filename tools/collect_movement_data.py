import csv
import os
import sys
import time
from datetime import datetime

import cv2

sys.path.append(os.path.abspath("."))

from ai.pose_tracker import PoseTracker
from ai.feature_extractor import extract_features, get_feature_names


LABEL_KEYS = {
    ord("1"): "left_save",
    ord("2"): "right_save",
    ord("3"): "high_save",
    ord("4"): "low_save",
    ord("5"): "idle",
}


def main():
    os.makedirs("data/ml", exist_ok=True)

    output_path = "data/ml/movement_samples.csv"
    file_exists = os.path.exists(output_path)

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    pose_tracker = PoseTracker()
    start_time = time.time()

    feature_names = get_feature_names()
    fieldnames = ["timestamp", "label"] + feature_names

    with open(output_path, mode="a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        print("Movement data collector started.")
        print("Press keys to save samples:")
        print("1 = left_save")
        print("2 = right_save")
        print("3 = high_save")
        print("4 = low_save")
        print("5 = idle")
        print("q = quit")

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

            cv2.putText(
                frame,
                "Collect Movement Data",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                frame,
                "1:left  2:right  3:high  4:low  5:idle  q:quit",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
            )

            cv2.putText(
                frame,
                f"Landmarks: {len(landmarks)}",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )

            cv2.imshow("PoseGoalix AI - Data Collector", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key in LABEL_KEYS:
                label = LABEL_KEYS[key]

                if not landmarks:
                    print(f"Skipped {label}: no landmarks detected.")
                    continue

                features = extract_features(landmarks)

                row = {
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "label": label,
                }

                for name, value in zip(feature_names, features):
                    row[name] = value

                writer.writerow(row)
                print(f"Saved sample: {label}")

    pose_tracker.close()
    cap.release()
    cv2.destroyAllWindows()

    print(f"Samples saved to: {output_path}")


if __name__ == "__main__":
    main()