import argparse
import asyncio
import json
import os
import time
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"
os.environ["ABSL_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import cv2
import websockets

from ai.pose_tracker import PoseTracker
from ai.detectors import add_detector_argument, create_detector


CONNECTED_CLIENTS = set()


async def register_client(websocket):
    CONNECTED_CLIENTS.add(websocket)
    print("Unity/client connected.")

    try:
        await websocket.wait_closed()
    finally:
        CONNECTED_CLIENTS.remove(websocket)
        print("Unity/client disconnected.")


async def broadcast_action(action_data):
    if not CONNECTED_CLIENTS:
        return

    message = json.dumps(action_data)

    disconnected_clients = []

    for client in CONNECTED_CLIENTS:
        try:
            await client.send(message)
        except Exception:
            disconnected_clients.append(client)

    for client in disconnected_clients:
        CONNECTED_CLIENTS.discard(client)


async def run_pose_server(movement_detector, detector_name, camera_index=0):
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        print(f"Error: Could not open camera {camera_index}. Try --camera 1.")
        return

    pose_tracker = PoseTracker()

    print(f"PoseGoalix AI Action Server started (detector: {detector_name}).")
    print("WebSocket running at: ws://localhost:8765")
    print("Press 'q' in the camera window to stop.")

    start_time = time.time()
    last_sent_action = None

    try:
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

            action_data = {
                "action": movement_result["action"],
                "status": movement_result["status"],
                "confidence": movement_result["confidence"],
                "timestamp": time.time(),
                "landmarks_detected": len(landmarks),
                "detector": detector_name,
            }

            await broadcast_action(action_data)

            current_action = action_data["action"]

            if current_action != last_sent_action:
                print(action_data)
                last_sent_action = current_action

            cv2.putText(
                frame,
                f"Action Server: {current_action}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )

            cv2.putText(
                frame,
                "ws://localhost:8765",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )

            cv2.imshow("PoseGoalix AI - Action Server", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            await asyncio.sleep(0.01)

    finally:
        pose_tracker.close()
        cap.release()
        cv2.destroyAllWindows()


async def main():
    parser = argparse.ArgumentParser(description="Stream detected actions over WebSocket.")
    add_detector_argument(parser)
    args = parser.parse_args()
    movement_detector, detector_name = create_detector(args.detector, args.model)

    async with websockets.serve(register_client, "localhost", 8765):
        await run_pose_server(movement_detector, detector_name, args.camera)


if __name__ == "__main__":
    asyncio.run(main())