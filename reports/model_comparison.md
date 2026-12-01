# Movement classifier comparison

Generated 2026-12-02 03:48.

## Data

- 2,299 labelled frames from 4 recording sessions (6,241 recorded in total)
- Frames from 1.0 s after each prompt, when the pose is held; earlier frames show the player still reacting and are not used for training or scoring
- Frames per action: left_save 477, right_save 463, high_save 466, low_save 448, idle 445
- Evaluation: 4-fold cross-validation grouped by session (each fold is scored on sessions the model never saw)
- Training used every 3 frame(s) of the training folds, since neighbouring frames at 30 fps are near-duplicates; scores are computed on every frame of the held-out sessions
- Rule thresholds were tuned on the training sessions of each fold and scored on the held-out session, like the models
- Rows marked "+ augmentation" were trained with mirrored and jittered copies of the training folds; test folds are always unmodified real recordings
- Excluded session 20261201_062837: torso was 0.38x its calibrated size; calibration happened at a different distance

## Results

| Detector | Accuracy | Macro F1 | left F1 | right F1 | high F1 | low F1 | idle F1 | Macro F1 per session (min–max) | Latency (ms/frame) |
|---|---|---|---|---|---|---|---|---|---|
| Rules, original thresholds (v1.0) | 0.516 | 0.491 | 0.29 | 0.76 | 0.79 | 0.46 | 0.15 | 0.34–0.59 | <0.01 |
| Rules, tuned thresholds | 0.737 | 0.733 | 0.83 | 0.82 | 0.78 | 0.58 | 0.65 | 0.46–0.92 | <0.01 |
| SVM (RBF) + augmentation **(selected)** | 0.815 | 0.813 | 0.90 | 0.85 | 0.85 | 0.73 | 0.74 | 0.59–0.91 | 0.52 |
| k-nearest neighbours | 0.812 | 0.813 | 0.91 | 0.86 | 0.86 | 0.71 | 0.72 | 0.58–0.91 | 0.27 |
| Random forest + augmentation | 0.813 | 0.811 | 0.86 | 0.83 | 0.86 | 0.77 | 0.73 | 0.50–0.94 | 2.50 |
| k-nearest neighbours + augmentation | 0.806 | 0.806 | 0.90 | 0.85 | 0.87 | 0.70 | 0.70 | 0.60–0.90 | 0.37 |
| Random forest | 0.803 | 0.803 | 0.90 | 0.73 | 0.86 | 0.80 | 0.72 | 0.46–0.93 | 2.51 |
| Logistic regression + augmentation | 0.800 | 0.799 | 0.86 | 0.81 | 0.87 | 0.73 | 0.72 | 0.56–0.90 | 0.11 |
| Neural network (TensorFlow) + augmentation | 0.800 | 0.797 | 0.87 | 0.84 | 0.86 | 0.71 | 0.71 | 0.52–0.91 | 18.23 |
| Neural network (TensorFlow) | 0.764 | 0.762 | 0.85 | 0.79 | 0.81 | 0.70 | 0.66 | 0.49–0.92 | 17.95 |
| SVM (RBF) | 0.750 | 0.749 | 0.87 | 0.72 | 0.83 | 0.69 | 0.63 | 0.46–0.88 | 0.50 |
| Logistic regression | 0.574 | 0.578 | 0.65 | 0.59 | 0.69 | 0.49 | 0.46 | 0.29–0.78 | 0.11 |

## Why this model

**SVM (RBF) + augmentation** had the highest macro F1 (0.813) among models that run within 5 ms per frame (0.52 ms measured). It is a kernel method that learns curved boundaries between actions and works well on small, scaled feature sets like this one. It was trained with mirrored and jittered copies of the training data.

The next best was k-nearest neighbours at 0.813 macro F1 and 0.27 ms per frame.

Random forest + augmentation, k-nearest neighbours, k-nearest neighbours + augmentation scored within 0.01 macro F1 of it. With 4 sessions, differences that small are within session-to-session variation (see the per-session range), so these models perform about equally well on this data; the selection simply follows the stated rule of highest macro F1 within the latency budget.

Against the rule-based detector with tuned thresholds (0.733 macro F1 on the same frames), the selected model improves on it by 0.080.

Its weakest action is `low_save` (F1 0.73); see the confusion matrix for which actions it is confused with.

## Effect of augmentation

Across 5 models, augmentation changed macro F1 on unseen sessions by +0.064 on average (from -0.007 to +0.221).

## Confusion matrices

![SVM (RBF) + augmentation](confusion_svm__rbf____augmentation.png)

![Rules, tuned thresholds](confusion_rules_tuned.png)
