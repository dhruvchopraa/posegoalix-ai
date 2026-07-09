IMPORTANT_LANDMARKS = [
    0,   # nose
    11,  # left shoulder
    12,  # right shoulder
    13,  # left elbow
    14,  # right elbow
    15,  # left wrist
    16,  # right wrist
    23,  # left hip
    24,  # right hip
    25,  # left knee
    26,  # right knee
    27,  # left ankle
    28,  # right ankle
]


def extract_features(landmarks):
    landmark_dict = {landmark["id"]: landmark for landmark in landmarks}

    features = []

    for landmark_id in IMPORTANT_LANDMARKS:
        landmark = landmark_dict.get(landmark_id)

        if landmark is None:
            features.extend([0, 0, 0, 0])
        else:
            features.extend(
                [
                    landmark["x"],
                    landmark["y"],
                    landmark["z"],
                    landmark["visibility"],
                ]
            )

    return features


def get_feature_names():
    feature_names = []

    for landmark_id in IMPORTANT_LANDMARKS:
        feature_names.extend(
            [
                f"lm_{landmark_id}_x",
                f"lm_{landmark_id}_y",
                f"lm_{landmark_id}_z",
                f"lm_{landmark_id}_visibility",
            ]
        )

    return feature_names