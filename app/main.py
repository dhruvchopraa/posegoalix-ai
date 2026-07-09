import time
import cv2
from ai.pose_tracker import PoseTracker


def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    pose_tracker = PoseTracker()

    print("Pose tracking started. Press 'q' to quit.")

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

        cv2.putText(
            frame,
            f"Landmarks detected: {len(landmarks)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        cv2.imshow("PoseGoalix AI - Pose Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    pose_tracker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()