"""Turn MediaPipe pose landmarks into features for the movement classifier.

Raw landmark coordinates depend on where the player stands and how far they
are from the camera, so a classifier trained on them learns positions rather
than movements. The features here are built to remove that:

* Pose shape: key joints expressed relative to the hip centre and divided by
  torso length, so they do not change when the player moves or the camera
  distance changes.
* Displacement: how far the body centre has moved from the neutral stance
  recorded during calibration, again in torso lengths.
* Motion: how the body centre and wrists moved over the last few frames,
  because a save is a movement, not a still pose.
* Reach: wrist height above the shoulders and sideways reach beyond them, the
  same cues the rule-based detector uses, given to the model directly.
"""

from collections import deque
import math

import numpy as np

NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26

REQUIRED = [L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST, L_HIP, R_HIP]
SHAPE_JOINTS = [
    ("nose", NOSE),
    ("l_shoulder", L_SHOULDER),
    ("r_shoulder", R_SHOULDER),
    ("l_elbow", L_ELBOW),
    ("r_elbow", R_ELBOW),
    ("l_wrist", L_WRIST),
    ("r_wrist", R_WRIST),
    ("l_knee", L_KNEE),
    ("r_knee", R_KNEE),
]

MOTION_WINDOW = 5  # frames, about 0.17 s at 30 fps

# Calibration only accepts a steady stance: each frame's body centre must stay
# within this many torso lengths of the calibration window's average, and its
# torso length within this fraction of the average. Anything more restarts
# calibration, so walking back from the laptop (even slowly) is not recorded as
# the neutral position, while normal tracking wobble (about 3%) is tolerated.
STEADY_CENTER_MOVE = 0.15
STEADY_TORSO_CHANGE = 0.10

# After calibration, if the player's torso stays this much smaller or larger
# than at calibration (they moved much closer or further away), recalibrate.
DISTANCE_RANGE = (0.75, 1.33)
DISTANCE_PATIENCE = 20  # frames


def feature_names():
    names = []
    for joint_name, _ in SHAPE_JOINTS:
        names += [f"{joint_name}_rel_x", f"{joint_name}_rel_y"]
    names += [
        "shift_x",
        "shift_y",
        "torso_ratio",
        "wrist_high",
        "wrist_low",
        "reach_left",
        "reach_right",
        "vel_center_x",
        "vel_center_y",
        "vel_l_wrist_x",
        "vel_l_wrist_y",
        "vel_r_wrist_x",
        "vel_r_wrist_y",
    ]
    return names


def _point(landmark_dict, landmark_id):
    landmark = landmark_dict.get(landmark_id)
    if landmark is None:
        return None
    return landmark["x"], landmark["y"]


def _midpoint(a, b):
    return (a[0] + b[0]) / 2, (a[1] + b[1]) / 2


class PoseFeatureBuilder:
    """Stateful feature builder: calibrates on a neutral stance, then emits one
    feature vector per frame.

    ``update`` returns a dict with ``status`` (``no_player``,
    ``incomplete_pose``, ``calibrating`` or ``ready``) and ``features`` (a
    NumPy array when ready, otherwise ``None``).
    """

    def __init__(self, calibration_frames=30, motion_window=MOTION_WINDOW):
        self.calibration_frames = calibration_frames
        self.motion_window = motion_window
        self._calibration = []
        self.neutral_center = None
        self.neutral_torso = None
        self._history = deque(maxlen=motion_window + 1)
        self._out_of_range = 0

    @property
    def calibrated(self):
        return self.neutral_center is not None

    def reset(self):
        self.__init__(self.calibration_frames, self.motion_window)

    def update(self, landmarks):
        if not landmarks:
            self._history.clear()
            return {"status": "no_player", "features": None}

        lm = {landmark["id"]: landmark for landmark in landmarks}
        if any(landmark_id not in lm for landmark_id in REQUIRED):
            self._history.clear()
            return {"status": "incomplete_pose", "features": None}

        l_sh, r_sh = _point(lm, L_SHOULDER), _point(lm, R_SHOULDER)
        l_hip, r_hip = _point(lm, L_HIP), _point(lm, R_HIP)
        l_wr, r_wr = _point(lm, L_WRIST), _point(lm, R_WRIST)

        shoulder_mid = _midpoint(l_sh, r_sh)
        hip_mid = _midpoint(l_hip, r_hip)
        center = _midpoint(shoulder_mid, hip_mid)
        torso = math.dist(shoulder_mid, hip_mid)
        if torso < 1e-6:
            return {"status": "incomplete_pose", "features": None}

        if self.calibrated:
            ratio = torso / self.neutral_torso
            if not DISTANCE_RANGE[0] <= ratio <= DISTANCE_RANGE[1]:
                self._out_of_range += 1
                if self._out_of_range >= DISTANCE_PATIENCE:
                    self.reset()
            else:
                self._out_of_range = 0

        if not self.calibrated:
            if self._calibration:
                n = len(self._calibration)
                mean_center = (sum(c[0] for c, _ in self._calibration) / n,
                               sum(c[1] for c, _ in self._calibration) / n)
                mean_torso = sum(t for _, t in self._calibration) / n
                moved = math.dist(center, mean_center) / torso
                resized = abs(torso - mean_torso) / mean_torso
                if moved > STEADY_CENTER_MOVE or resized > STEADY_TORSO_CHANGE:
                    self._calibration = []
            self._calibration.append((center, torso))
            if len(self._calibration) >= self.calibration_frames:
                xs = [c[0] for c, _ in self._calibration]
                ys = [c[1] for c, _ in self._calibration]
                self.neutral_center = (sum(xs) / len(xs), sum(ys) / len(ys))
                self.neutral_torso = sum(t for _, t in self._calibration) / len(self._calibration)
            return {"status": "calibrating", "features": None}

        scale = self.neutral_torso

        def rel(point):
            if point is None:
                return 0.0, 0.0
            return (point[0] - hip_mid[0]) / torso, (point[1] - hip_mid[1]) / torso

        features = []
        for _, landmark_id in SHAPE_JOINTS:
            features.extend(rel(_point(lm, landmark_id)))

        shift_x = (center[0] - self.neutral_center[0]) / scale
        shift_y = (center[1] - self.neutral_center[1]) / scale
        torso_ratio = torso / scale

        # Image y grows downward, so "above the shoulders" is a smaller y.
        wrist_high = (shoulder_mid[1] - min(l_wr[1], r_wr[1])) / torso
        wrist_low = (max(l_wr[1], r_wr[1]) - hip_mid[1]) / torso
        reach_left = (min(l_sh[0], r_sh[0]) - min(l_wr[0], r_wr[0])) / torso
        reach_right = (max(l_wr[0], r_wr[0]) - max(l_sh[0], r_sh[0])) / torso

        rel_l_wr, rel_r_wr = rel(l_wr), rel(r_wr)
        self._history.append((center, rel_l_wr, rel_r_wr))
        oldest = self._history[0]
        vel_center = ((center[0] - oldest[0][0]) / scale, (center[1] - oldest[0][1]) / scale)
        vel_l = (rel_l_wr[0] - oldest[1][0], rel_l_wr[1] - oldest[1][1])
        vel_r = (rel_r_wr[0] - oldest[2][0], rel_r_wr[1] - oldest[2][1])

        features += [
            shift_x,
            shift_y,
            torso_ratio,
            wrist_high,
            wrist_low,
            reach_left,
            reach_right,
            *vel_center,
            *vel_l,
            *vel_r,
        ]
        return {"status": "ready", "features": np.asarray(features, dtype=np.float32)}
