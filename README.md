# PoseGoalix AI

A Kinect-style football goalkeeper game that runs on a laptop webcam alone. You stand in front of the camera, virtual shots come at the goal, and you save them by diving, reaching and crouching. Every shot is logged, and a dashboard breaks down how you played.

## How it works

```mermaid
flowchart LR
    A[Webcam] --> B[OpenCV<br/>frame capture]
    B --> C[MediaPipe<br/>Pose Landmarker]
    C --> D[Movement detector<br/>classifier or rules]
    D --> E[Arcade goalkeeper game]
    E --> F[Session log<br/>CSV per shot]
    F --> G[Streamlit<br/>dashboard]
    D --> H[WebSocket<br/>action server]
    H --> I[External clients<br/>e.g. a 3D renderer]
```

1. **Pose tracking.** OpenCV reads each webcam frame and MediaPipe's Pose Landmarker returns 33 body landmarks.
2. **Calibration.** For the first 30 frames you stand still, and the detector records your neutral body centre.
3. **Movement detection.** Each frame is classified as one of the actions below, either by the trained classifier (see [Movement classifier](#movement-classifier)) or by the rule-based detector, which compares shoulders, hips and wrists against the calibrated baseline:

   | Action | Trigger |
   |---|---|
   | `high_save` | a wrist rises above the shoulder line |
   | `low_save` | body drops below the baseline, or wrists drop to hip level |
   | `left_save` / `right_save` | body shifts sideways, or a wrist reaches past the shoulder |
   | `idle` | none of the above |
   | `calibrating`, `no_player`, `incomplete_pose` | game pauses until you are fully in frame |

4. **Game.** 20 shots per round, aimed left, right, high or low. A save only counts if you move into the matching pose *after* the shot starts, so holding a pose in advance does not register. Between shots the game waits until you are back in a neutral stance (or 2.5 s at most) before firing the next one. Shots get faster as the round goes on (Beginner 1.8 s, Intermediate 1.4 s, Advanced 1.1 s), and points reward faster reactions and save streaks.
5. **Analytics.** Every shot is written to `data/sessions/` with the required action, your action, the result, reaction time, points, streak and difficulty. The Streamlit dashboard shows save rate, best streak, average and best reaction time, strongest and weakest save zones, reaction-time trend and a difficulty breakdown.

## Getting started

Requires Python 3.10+ and a webcam.

```bash
git clone https://github.com/dhruvchopraa/posegoalix-ai.git
cd posegoalix-ai
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

| Command | What it does |
|---|---|
| `python -m app.main` | Play. Press `q` to quit, `r` to restart after a round. Uses the trained classifier if `models/movement_classifier.joblib` exists, otherwise the rules; force one with `--detector ml` or `--detector rules`. |
| `streamlit run dashboard/app.py` | Open the analytics dashboard for any saved session. |
| `python -m tools.record_training_data` | Record a labelled training session (about 2 minutes). |
| `python -m tools.train_classifiers` | Train and compare classifiers, save the best and write `reports/model_comparison.md`. |
| `python -m app.action_server` | Stream detected actions as JSON over `ws://localhost:8765`. |
| `python tools/action_client.py` | Print the action stream, to check the server. |
| `python -m pytest` | Run the test suite (`pip install pytest` first). |

All camera commands accept `--camera N`. On a Mac with an iPhone nearby, Continuity Camera can take camera 0 and send black frames; use `--camera 1` for the built-in webcam, or turn off Continuity Camera on the phone.

### How to play

Stand far enough back that your shoulders, hips and wrists are all visible, keep still while the game calibrates, then react to each shot:

```text
SAVE LEFT   move or reach left
SAVE RIGHT  move or reach right
SAVE HIGH   raise your hands
SAVE LOW    squat or reach low
```

## Movement classifier

Version 2.0 replaces hand-tuned thresholds with a classifier trained on recorded movements, and measures whether it actually does better.

**Labelled data without touching the keyboard.** `tools/record_training_data.py` prompts one action at a time (SAVE LEFT, SAVE HIGH, STAY STILL...) and labels every frame during the prompt automatically, skipping the first 0.35 s while the player reacts. The rule-based detector runs on the same frames and its prediction is saved too, so both approaches are scored on identical data.

**Features that describe movement, not position.** Raw landmark coordinates change when the player steps sideways or moves closer to the camera. `ai/pose_features.py` instead uses:

- joint positions relative to the hip centre, divided by torso length
- body displacement from the calibrated neutral stance
- body and wrist velocity over the last five frames
- wrist height above the shoulders and sideways reach beyond them

**A fair comparison.** `tools/train_classifiers.py` trains logistic regression, an RBF-kernel SVM, a random forest and k-nearest neighbours with scikit-learn, plus a small TensorFlow neural network when TensorFlow is installed (`pip install -r requirements-tensorflow.txt`). Evaluation is cross-validated **by session**: every fold is scored on recordings the model never saw. Neighbouring frames are near-duplicates, so a random frame split would leak them into the test set and inflate the scores.

**Augmentation, measured honestly.** Each model is also trained with mirrored copies (a left save flipped horizontally is a right save) and lightly jittered copies of the training folds. Test folds are never augmented, so the report shows whether augmentation helps on real, unseen recordings.

**Choosing the model.** The selected model has the best macro F1 (every action weighted equally) among models that classify a frame in under 5 ms, a small share of the roughly 33 ms available per frame at 30 fps. In the game, its probabilities are averaged over the last four frames and anything below 55% confidence counts as idle, which stops predictions flickering between actions.

### Results

See [`reports/model_comparison.md`](reports/model_comparison.md) for the full comparison, per-action scores, latency, confusion matrices and the reasoning behind the selected model.

## Project structure

```text
posegoalix-ai/
  app/
    main.py                     game entry point
    action_server.py            WebSocket stream of detected actions
  ai/
    pose_tracker.py             MediaPipe Pose Landmarker wrapper
    movement_detector.py        calibrated rule-based action detection (baseline)
    pose_features.py            normalised pose, displacement and motion features
    ml_movement_detector.py     classifier-based detection with smoothing
    keras_mlp.py                TensorFlow network with a scikit-learn interface
    detectors.py                chooses the classifier or the rules
  game/
    arcade_goalkeeper_mode.py   game loop, rendering, scoring, difficulty
    session_logger.py           per-shot CSV logging
  dashboard/
    app.py                      Streamlit analytics dashboard
  tools/
    record_training_data.py     prompted, automatically labelled recording sessions
    train_classifiers.py        model training, comparison and selection
    action_client.py            sample WebSocket client
  models/
    pose_landmarker_lite.task   MediaPipe pose model
    movement_classifier.joblib  trained movement classifier
  data/
    sessions/                   one CSV per played game
    ml/sessions/                labelled training recordings
  reports/                      model comparison, metrics and confusion matrices
  tests/                        unit tests, including an end-to-end training run on synthetic poses
  docs/architecture.md
```

## Action server

`app/action_server.py` runs the same tracking and detection without the game window and broadcasts every frame's result to connected clients:

```json
{"action": "left_save", "status": "Left save detected", "confidence": 0.85,
 "timestamp": 1752335476.21, "landmarks_detected": 33}
```

This keeps the game logic independent of how it is drawn, so any engine that can open a WebSocket can use the webcam as a controller.

## Possible extensions

- **Sequence model.** An LSTM over short windows of frames, to compare against the single-frame classifiers.
- **3D client.** A game engine client driven by the action server.
- **More modes.** Penalty kicks and a reflex-training drill.

## Tech stack

Python, OpenCV, MediaPipe, scikit-learn, TensorFlow, NumPy, pandas, Matplotlib, Streamlit, WebSockets.
