import cv2
import mediapipe as mp


class PoseTracker:
    def __init__(self, model_path="models/pose_landmarker_lite.task"):
        BaseOptions = mp.tasks.BaseOptions
        PoseLandmarker = mp.tasks.vision.PoseLandmarker
        PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=VisionRunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self.landmarker = PoseLandmarker.create_from_options(options)

    def process_frame(self, frame, timestamp_ms):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        return self.landmarker.detect_for_video(mp_image, timestamp_ms)

    def get_landmarks(self, frame, result):
        landmarks = []

        if not result.pose_landmarks:
            return landmarks

        height, width, _ = frame.shape

        for index, landmark in enumerate(result.pose_landmarks[0]):
            landmarks.append(
                {
                    "id": index,
                    "x": landmark.x,
                    "y": landmark.y,
                    "z": landmark.z,
                    "visibility": landmark.visibility,
                    "pixel_x": int(landmark.x * width),
                    "pixel_y": int(landmark.y * height),
                }
            )

        return landmarks

    def draw_landmarks(self, frame, landmarks):
        # Draw landmark dots
        for landmark in landmarks:
            x = landmark["pixel_x"]
            y = landmark["pixel_y"]

            cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

        # Basic skeleton connections
        connections = [
            (11, 12),  # shoulders
            (11, 13), (13, 15),  # left arm
            (12, 14), (14, 16),  # right arm
            (11, 23), (12, 24),  # torso
            (23, 24),  # hips
            (23, 25), (25, 27),  # left leg
            (24, 26), (26, 28),  # right leg
        ]

        landmark_dict = {landmark["id"]: landmark for landmark in landmarks}

        for start_id, end_id in connections:
            if start_id in landmark_dict and end_id in landmark_dict:
                start = landmark_dict[start_id]
                end = landmark_dict[end_id]

                cv2.line(
                    frame,
                    (start["pixel_x"], start["pixel_y"]),
                    (end["pixel_x"], end["pixel_y"]),
                    (0, 255, 255),
                    2,
                )

        return frame

    def close(self):
        self.landmarker.close()