# PoseGoalix AI

A Kinect-style football goalkeeper game that runs on a laptop webcam alone. You stand in front of the camera, virtual shots come at the goal, and you save them by diving, reaching and crouching. Every shot is logged, and a dashboard breaks down how you played.

## How it works

```mermaid
flowchart LR
    A[Webcam] --> B[OpenCV<br/>frame capture]
    B --> C[MediaPipe<br/>Pose Landmarker]
    C --> D[Movement detector<br/>calibrated rules]
    D --> E[Arcade goalkeeper game]
    E --> F[Session log<br/>CSV per shot]
    F --> G[Streamlit<br/>dashboard]
    D --> H[WebSocket<br/>action server]
    H --> I[External clients<br/>e.g. a 3D renderer]
```

1. **Pose tracking.** OpenCV reads each webcam frame and MediaPipe's Pose Landmarker returns 33 body landmarks.
2. **Calibration.** For the first 30 frames you stand still, and the detector records your neutral body centre.
3. **Movement detection.** Each frame, the detector compares shoulders, hips and wrists against that baseline and returns one of:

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
| `python -m app.main` | Play. Press `q` to quit, `r` to restart after a round. |
| `streamlit run dashboard/app.py` | Open the analytics dashboard for any saved session. |
| `python -m app.action_server` | Stream detected actions as JSON over `ws://localhost:8765`. |
| `python tools/action_client.py` | Print the action stream, to check the server. |
| `python -m pytest` | Run the test suite (`pip install pytest` first). |

### How to play

Stand far enough back that your shoulders, hips and wrists are all visible, keep still while the game calibrates, then react to each shot:

```text
SAVE LEFT   move or reach left
SAVE RIGHT  move or reach right
SAVE HIGH   raise your hands
SAVE LOW    squat or reach low
```

## Project structure

```text
posegoalix-ai/
  app/
    main.py                     game entry point
    action_server.py            WebSocket stream of detected actions
  ai/
    pose_tracker.py             MediaPipe Pose Landmarker wrapper
    movement_detector.py        calibrated rule-based action detection
    feature_extractor.py        landmark features for movement datasets
  game/
    arcade_goalkeeper_mode.py   game loop, rendering, scoring, difficulty
    session_logger.py           per-shot CSV logging
  dashboard/
    app.py                      Streamlit analytics dashboard
  tools/
    action_client.py            sample WebSocket client
    collect_movement_data.py    record labelled movement samples
  models/
    pose_landmarker_lite.task   MediaPipe pose model
  data/sessions/                one CSV per played session (sample included)
  tests/                        unit tests for detection, game rules and logging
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

- **Learned movement classifier.** `tools/collect_movement_data.py` records labelled landmark features; with enough samples per action, a trained classifier could be compared against the rule-based detector.
- **3D client.** A game engine client driven by the action server.
- **More modes.** Penalty kicks and a reflex-training drill.

## Tech stack

Python, OpenCV, MediaPipe, NumPy, pandas, Streamlit, WebSockets.
