class MovementDetector:
    def __init__(self):
        self.calibration_frames = 30
        self.frame_count = 0

        self.neutral_center_x = None
        self.neutral_center_y = None

        self.center_x_values = []
        self.center_y_values = []

        self.move_threshold = 0.10
        self.high_threshold = 0.08
        self.low_threshold = 0.07
        self.reach_threshold = 0.10

    def _get_landmark(self, landmarks, landmark_id):
        for landmark in landmarks:
            if landmark["id"] == landmark_id:
                return landmark
        return None

    def _calculate_body_center(self, left_shoulder, right_shoulder, left_hip, right_hip):
        center_x = (
            left_shoulder["x"]
            + right_shoulder["x"]
            + left_hip["x"]
            + right_hip["x"]
        ) / 4

        center_y = (
            left_shoulder["y"]
            + right_shoulder["y"]
            + left_hip["y"]
            + right_hip["y"]
        ) / 4

        return center_x, center_y

    def _calibrate(self, center_x, center_y):
        self.center_x_values.append(center_x)
        self.center_y_values.append(center_y)
        self.frame_count += 1

        if self.frame_count >= self.calibration_frames:
            self.neutral_center_x = sum(self.center_x_values) / len(self.center_x_values)
            self.neutral_center_y = sum(self.center_y_values) / len(self.center_y_values)

        return {
            "action": "calibrating",
            "status": "Stand still for calibration",
            "confidence": 0.0,
        }

    def detect_action(self, landmarks):
        if not landmarks:
            return {
                "action": "no_player",
                "status": "No player detected",
                "confidence": 0.0,
            }

        left_shoulder = self._get_landmark(landmarks, 11)
        right_shoulder = self._get_landmark(landmarks, 12)
        left_wrist = self._get_landmark(landmarks, 15)
        right_wrist = self._get_landmark(landmarks, 16)
        left_hip = self._get_landmark(landmarks, 23)
        right_hip = self._get_landmark(landmarks, 24)

        required_landmarks = [
            left_shoulder,
            right_shoulder,
            left_wrist,
            right_wrist,
            left_hip,
            right_hip,
        ]

        if any(landmark is None for landmark in required_landmarks):
            return {
                "action": "incomplete_pose",
                "status": "Full body not visible",
                "confidence": 0.0,
            }

        center_x, center_y = self._calculate_body_center(
            left_shoulder,
            right_shoulder,
            left_hip,
            right_hip,
        )

        if self.neutral_center_x is None or self.neutral_center_y is None:
            return self._calibrate(center_x, center_y)

        shoulder_y = (left_shoulder["y"] + right_shoulder["y"]) / 2
        hip_y = (left_hip["y"] + right_hip["y"]) / 2

        highest_wrist_y = min(left_wrist["y"], right_wrist["y"])
        lowest_wrist_y = max(left_wrist["y"], right_wrist["y"])

        body_shift_x = center_x - self.neutral_center_x
        body_shift_y = center_y - self.neutral_center_y

        left_reach = min(left_wrist["x"], right_wrist["x"]) < min(
            left_shoulder["x"],
            right_shoulder["x"],
        ) - self.reach_threshold

        right_reach = max(left_wrist["x"], right_wrist["x"]) > max(
            left_shoulder["x"],
            right_shoulder["x"],
        ) + self.reach_threshold

        hands_high = highest_wrist_y < shoulder_y - self.high_threshold
        hands_low = lowest_wrist_y > hip_y - 0.02
        body_low = body_shift_y > self.low_threshold

        moved_left = body_shift_x < -self.move_threshold or left_reach
        moved_right = body_shift_x > self.move_threshold or right_reach

        if hands_high:
            return {
                "action": "high_save",
                "status": "High save detected",
                "confidence": 0.9,
            }

        if hands_low or body_low:
            return {
                "action": "low_save",
                "status": "Low save detected",
                "confidence": 0.85,
            }

        if moved_left:
            return {
                "action": "left_save",
                "status": "Left save detected",
                "confidence": 0.85,
            }

        if moved_right:
            return {
                "action": "right_save",
                "status": "Right save detected",
                "confidence": 0.85,
            }

        return {
            "action": "idle",
            "status": "Waiting for movement",
            "confidence": 0.6,
        }