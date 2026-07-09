# PoseGoalix AI

PoseGoalix AI is a MacBook-camera based football goalkeeper game that uses real-time pose estimation, body movement detection, gameplay scoring, and performance analytics.

The project is inspired by Kinect-style sports games, but works using only a laptop webcam.

## Project Overview

The player stands in front of the MacBook camera and saves virtual football shots by moving their body.

The system tracks the player, detects movements, runs a goalkeeper game mode, logs every shot attempt, and shows a performance dashboard after each session.

## Core Features

* Real-time webcam input
* AI-powered body pose tracking
* Movement detection from body landmarks
* Goalkeeper game mode
* Virtual football shot system
* Save and miss detection
* Score and streak system
* Difficulty progression
* Session data logging
* Streamlit performance dashboard

## Game Modes

### Current Mode

* Goalkeeper Mode

### Planned Modes

* Penalty Kick Mode
* Reflex Training Mode

## Tech Stack

* Python
* OpenCV
* MediaPipe
* Pygame
* pandas
* Streamlit
* scikit-learn

## How It Works

```text
MacBook Camera
      ↓
OpenCV Frame Capture
      ↓
MediaPipe Pose Detection
      ↓
Body Landmark Extraction
      ↓
Movement Detection
      ↓
Goalkeeper Game Logic
      ↓
Shot Result and Scoring
      ↓
Session Data Logging
      ↓
Analytics Dashboard
```

## Detected Actions

The current version detects:

* `left_save`
* `right_save`
* `high_save`
* `low_save`
* `idle`
* `no_player`
* `calibrating`
* `incomplete_pose`

## Project Structure

```text
posegoalix-ai/
  app/
    main.py

  ai/
    pose_tracker.py
    movement_detector.py

  game/
    goalkeeper_mode.py
    session_logger.py

  dashboard/
    app.py

  data/
    sessions/

  models/
    pose_landmarker_lite.task

  assets/
    screenshots/
    demo/

  docs/
    project_plan.md

  README.md
  requirements.txt
  .gitignore
```

## Setup Instructions

Clone the repo:

```bash
git clone https://github.com/dhruvchopraa/posegoalix-ai.git
cd posegoalix-ai
```

Create a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the game:

```bash
python -m app.main
```

Run the analytics dashboard:

```bash
streamlit run dashboard/app.py
```

## How to Play

1. Stand in front of the MacBook camera.
2. Stay still for calibration.
3. Watch the save instruction on screen.
4. Move your body to match the shot direction.
5. Save as many shots as possible.
6. Open the dashboard to review your session.

Example movements:

```text
SAVE LEFT   -> move or reach left
SAVE RIGHT  -> move or reach right
SAVE HIGH   -> raise hands
SAVE LOW    -> squat or reach low
```

## Goalkeeper Mode

In Goalkeeper Mode, the game shoots virtual footballs toward different goal zones.

The player must react using body movement.

Current save zones:

* Left
* Right
* High
* Low

The game tracks:

* Score
* Saves
* Misses
* Save percentage
* Streak
* Difficulty level
* Reaction time

## Difficulty Progression

The game becomes harder as the session progresses.

```text
Beginner      -> slower shots
Intermediate  -> faster shots
Advanced      -> fastest shots
```

## Session Data Logging

Every shot attempt is saved as session data.

Each row tracks:

```text
timestamp
shot_number
shot_name
required_action
player_action
result
reaction_time
points
streak
score
difficulty
```

Session files are saved in:

```text
data/sessions/
```

## Analytics Dashboard

The Streamlit dashboard shows:

* Final score
* Save rate
* Total saves
* Best streak
* Average reaction time
* Best reaction time
* Strongest save zone
* Weakest save zone
* Reaction time trend
* Difficulty breakdown
* Raw session data

## Data Science Angle

This project is designed as more than a game. It demonstrates:

* Computer vision
* Real-time pose estimation
* Human movement recognition
* Time-series movement data
* Feature engineering from body landmarks
* Sports performance analytics
* Data visualization
* Future ML model training

## Current Status

Working prototype:

* Webcam capture
* Pose tracking
* Movement detection
* Goalkeeper game mode
* Difficulty progression
* Session logging
* Streamlit analytics dashboard

## Roadmap

### Phase 1: Core Prototype

Status: Complete

* Set up GitHub repo
* Create project structure
* Add webcam capture
* Add pose tracking
* Add movement detection
* Add goalkeeper game mode

### Phase 2: Data Layer

Status: Complete

* Log every shot attempt
* Track reaction time
* Track save or miss result
* Track score
* Track streak
* Track difficulty

### Phase 3: Analytics Dashboard

Status: Complete

* Show final score
* Show save rate
* Show reaction time
* Show strongest and weakest zones
* Show difficulty breakdown
* Show raw session data

### Phase 4: Portfolio Polish

Status: In progress

* Improve README
* Add screenshots
* Add demo video
* Add architecture diagram
* Add setup instructions

### Phase 5: Machine Learning Upgrade

Status: Planned

* Collect movement samples
* Train action classifier
* Compare rule-based and ML detection
* Add confusion matrix
* Add model evaluation section

### Phase 6: Game Expansion

Status: Planned

* Add Penalty Kick Mode
* Add Reflex Training Mode
* Add player profiles
* Add session history comparison

## Future Improvements

* Add Penalty Kick Mode
* Add Reflex Training Mode
* Train a movement classification model
* Compare rule-based detection vs ML detection
* Add player profiles
* Add session history comparison
* Improve game visuals
* Add sound effects
* Add demo video and screenshots
* Add architecture diagram
* Add model evaluation section

## Portfolio Positioning

PoseGoalix AI is a real-time computer vision project that combines AI pose estimation, movement detection, football gameplay, and sports performance analytics.

It shows how webcam-based human motion tracking can be used to create a Kinect-style football training experience without Kinect hardware.
