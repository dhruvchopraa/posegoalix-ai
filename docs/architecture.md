# PoseGoalix AI Architecture

## System Flow

```text
MacBook Camera
      ↓
OpenCV Video Capture
      ↓
MediaPipe Pose Landmarker
      ↓
Body Landmark Extraction
      ↓
Movement Detector
      ↓
Goalkeeper Game Engine
      ↓
Shot Result + Scoring
      ↓
Session Logger
      ↓
Streamlit Analytics Dashboard
```

## Core Modules

### 1. App Entry Point

File:

```text
app/main.py
```

Purpose:

* Starts the camera
* Runs pose tracking
* Runs movement detection
* Runs goalkeeper mode
* Displays the game window

### 2. Pose Tracker

File:

```text
ai/pose_tracker.py
```

Purpose:

* Reads each video frame
* Sends frame to MediaPipe Pose Landmarker
* Extracts body landmarks
* Draws skeleton points and lines

### 3. Movement Detector

File:

```text
ai/movement_detector.py
```

Purpose:

* Reads pose landmarks
* Calibrates neutral body position
* Detects body movement
* Returns football actions

Detected actions:

```text
left_save
right_save
high_save
low_save
idle
calibrating
no_player
incomplete_pose
```

### 4. Goalkeeper Mode

File:

```text
game/arcade_goalkeeper_mode.py
```

Purpose:

* Draws the arcade game screen with OpenCV
* Shoots virtual footballs at four zones
* Accepts a save only when the player moves into the matching pose after the shot starts
* Calculates saves and misses
* Updates score and streak
* Controls difficulty

### 5. Session Logger

File:

```text
game/session_logger.py
```

Purpose:

* Saves every shot attempt
* Stores reaction time
* Stores save or miss result
* Stores score, streak, and difficulty

### 6. Analytics Dashboard

File:

```text
dashboard/app.py
```

Purpose:

* Reads saved session CSV files
* Shows final score
* Shows save rate
* Shows reaction time
* Shows strongest and weakest zones
* Shows performance charts

## Data Flow

```text
Frame
  → Pose landmarks
  → Movement action
  → Game result
  → Session row
  → Dashboard chart
```

## Why This Architecture Works

The project is split into independent modules so each part can be improved separately.

For example:

* The pose tracker can be upgraded without changing the game.
* The movement detector can later use ML instead of rules.
* The dashboard can read the same session data even if the game modes expand.
* New game modes can reuse the same pose and movement system.

## Action Server

File:

```text
app/action_server.py
```

Purpose:

* Runs pose tracking and movement detection without the game window
* Broadcasts each frame's action as JSON over `ws://localhost:8765`
* Lets any WebSocket client (for example a 3D game engine) use the webcam as a controller

## Tests

Folder:

```text
tests/
```

Purpose:

* Checks movement detection against synthetic landmarks
* Checks scoring, difficulty progression and save rules
* Checks per-shot CSV logging


## Movement Classifier (v2.0)

Files:

```text
ai/pose_features.py
ai/ml_movement_detector.py
ai/detectors.py
tools/record_training_data.py
tools/train_classifiers.py
```

Purpose:

* Builds position- and distance-independent features from pose landmarks
* Records prompted, automatically labelled training sessions, storing the rule detector's prediction for each frame
* Trains scikit-learn and TensorFlow models with session-grouped cross-validation
* Selects the best model within a real-time latency budget and reports it against the rule-based baseline
* Plugs into the game and action server through the same `detect_action` interface as the rules
