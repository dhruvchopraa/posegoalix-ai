import random
import time
from datetime import datetime

import cv2
import numpy as np


class ArcadeGoalkeeperMode:
    def __init__(self, total_shots=20, logger=None):
        self.total_shots = total_shots
        self.logger = logger

        self.canvas_width = 1280
        self.canvas_height = 720

        self.score = 0
        self.saves = 0
        self.attempts = 0
        self.streak = 0
        self.best_streak = 0

        self.phase = "ready"
        self.current_shot = None
        self.shot_start_time = None
        # A save only counts once the player has been seen outside the required
        # pose during the current shot, so holding a pose in advance does not
        # produce instant saves with near-zero reaction times.
        self.ready_for_save = False

        # Between shots the player returns to neutral; the next shot starts once
        # they have been idle for a few frames, or after a timeout so the game
        # never stalls.
        self.reset_start_time = None
        self.idle_frames = 0
        self.idle_frames_needed = 4
        self.reset_timeout = 2.5

        self.feedback_message = ""
        self.feedback_color = (255, 255, 255)
        self.feedback_start_time = None
        self.feedback_duration = 1.0

        self.difficulty = "Beginner"
        self.shot_duration = 1.8

        self.game_over = False

        self.shot_types = [
            {
                "name": "LEFT",
                "required_action": "left_save",
                "target": (420, 390),
                "mini_target": (0.25, 0.55),
            },
            {
                "name": "RIGHT",
                "required_action": "right_save",
                "target": (860, 390),
                "mini_target": (0.75, 0.55),
            },
            {
                "name": "HIGH",
                "required_action": "high_save",
                "target": (640, 290),
                "mini_target": (0.50, 0.25),
            },
            {
                "name": "LOW",
                "required_action": "low_save",
                "target": (640, 540),
                "mini_target": (0.50, 0.80),
            },
        ]

    def _draw_panel(self, canvas, x1, y1, x2, y2, color=(10, 25, 35), alpha=0.78):
        overlay = canvas.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 220, 255), 2)
        return cv2.addWeighted(overlay, alpha, canvas, 1 - alpha, 0)

    def _put_text(self, canvas, text, x, y, scale=0.8, color=(255, 255, 255), thickness=2):
        cv2.putText(
            canvas,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )

    def _create_background(self):
        canvas = np.zeros((self.canvas_height, self.canvas_width, 3), dtype=np.uint8)

        # Sky
        for y in range(0, 260):
            blue = int(190 - y * 0.25)
            canvas[y, :] = (blue, 135, 35)

        # Stadium crowd
        cv2.rectangle(canvas, (0, 190), (1280, 330), (35, 35, 55), -1)
        for i in range(0, 1280, 18):
            color = (
                random.randint(40, 120),
                random.randint(80, 180),
                random.randint(120, 255),
            )
            cv2.circle(canvas, (i, random.randint(210, 310)), 2, color, -1)

        # Stadium roof and lights
        cv2.line(canvas, (0, 180), (1280, 180), (230, 230, 230), 3)
        for x in [250, 500, 760, 1020]:
            cv2.circle(canvas, (x, 180), 18, (255, 255, 230), -1)
            cv2.circle(canvas, (x, 180), 32, (120, 180, 255), 2)

        # Pitch
        cv2.rectangle(canvas, (0, 330), (1280, 720), (38, 130, 42), -1)

        # Grass stripes
        for i in range(0, 1280, 120):
            color = (35, 115, 38) if (i // 120) % 2 == 0 else (45, 145, 48)
            pts = np.array([[i, 330], [i + 160, 330], [i + 60, 720], [i - 100, 720]])
            cv2.fillPoly(canvas, [pts], color)

        # Pitch lines
        cv2.line(canvas, (0, 610), (1280, 610), (230, 230, 230), 2)
        cv2.ellipse(canvas, (640, 610), (260, 90), 0, 180, 360, (230, 230, 230), 2)

        # Distant goal
        cv2.rectangle(canvas, (510, 305), (770, 445), (245, 245, 245), 3)
        for x in range(520, 770, 25):
            cv2.line(canvas, (x, 305), (x, 445), (150, 150, 150), 1)
        for y in range(320, 445, 20):
            cv2.line(canvas, (510, y), (770, y), (150, 150, 150), 1)

        # Shooter
        cv2.circle(canvas, (640, 270), 16, (40, 40, 220), -1)
        cv2.line(canvas, (640, 286), (640, 340), (40, 40, 220), 6)
        cv2.line(canvas, (640, 320), (610, 365), (40, 40, 220), 5)
        cv2.line(canvas, (640, 320), (675, 360), (40, 40, 220), 5)

        return canvas

    def _draw_brand(self, canvas):
        self._put_text(canvas, "PoseGoalix", 40, 48, 1.0, (255, 255, 255), 3)
        self._put_text(canvas, "AI", 235, 48, 1.0, (0, 255, 255), 3)
        
        return canvas

    def _draw_score_hud(self, canvas):
        canvas = self._draw_panel(canvas, 35, 65, 300, 180)

        cv2.rectangle(canvas, (55, 85), (130, 160), (0, 210, 255), -1)
        cv2.circle(canvas, (92, 115), 23, (50, 70, 95), -1)
        cv2.circle(canvas, (92, 105), 10, (230, 230, 230), -1)
        cv2.rectangle(canvas, (75, 124), (110, 150), (230, 230, 230), -1)

        self._put_text(canvas, "SCORE", 155, 100, 0.55, (220, 220, 220), 2)
        self._put_text(canvas, str(self.score), 155, 145, 1.25, (255, 255, 255), 3)
        self._put_text(canvas, f"STREAK x{self.streak}", 155, 170, 0.55, (70, 255, 120), 2)

        return canvas

    def _draw_round_progress(self, canvas):
        canvas = self._draw_panel(canvas, 510, 20, 770, 92, alpha=0.88)

        for i in range(self.total_shots):
            if i >= 10:
                break

            x = 540 + i * 22
            y = 42

            if i < self.attempts:
                cv2.circle(canvas, (x, y), 8, (60, 255, 120), -1)
            else:
                cv2.circle(canvas, (x, y), 8, (255, 255, 255), 2)

        self._put_text(
            canvas,
            f"SHOT {min(self.attempts + 1, self.total_shots)} OF {self.total_shots}",
            545,
            78,
            0.7,
            (255, 255, 255),
            2,
        )

        return canvas

    def _draw_action_panel(self, canvas):
        canvas = self._draw_panel(canvas, 70, 320, 250, 470)

        items = [
            ("HIGH", (0, 255, 255)),
            ("LEFT", (80, 255, 120)),
            ("RIGHT", (80, 255, 120)),
            ("LOW", (255, 180, 40)),
        ]

        y = 355
        for label, color in items:
            marker = ">"
            if label == "HIGH":
                marker = "^"
            elif label == "LOW":
                marker = "v"

            self._put_text(canvas, marker, 95, y, 0.75, color, 2)
            self._put_text(canvas, label, 130, y, 0.65, color, 2)
            y += 32

        return canvas

    def _draw_keeper_avatar(self, canvas):
        overlay = canvas.copy()

        color = (60, 255, 180)
        center_x = 640
        base_y = 635

        # Body glow
        cv2.circle(overlay, (center_x, 430), 32, color, 2)
        cv2.line(overlay, (center_x, 462), (center_x, 560), color, 8)

        # Arms
        cv2.line(overlay, (center_x, 500), (500, 455), color, 8)
        cv2.line(overlay, (center_x, 500), (780, 455), color, 8)
        cv2.circle(overlay, (490, 452), 13, color, 2)
        cv2.circle(overlay, (790, 452), 13, color, 2)

        # Legs
        cv2.line(overlay, (center_x, 560), (555, base_y), color, 8)
        cv2.line(overlay, (center_x, 560), (725, base_y), color, 8)
        cv2.line(overlay, (555, base_y), (520, 675), color, 6)
        cv2.line(overlay, (725, base_y), (760, 675), color, 6)

        # Jersey number
        self._put_text(overlay, "1", center_x - 16, 535, 1.4, (220, 255, 235), 3)

        return cv2.addWeighted(overlay, 0.48, canvas, 0.52, 0)

    def _draw_ball_and_target(self, canvas):
        if not self.current_shot or not self.shot_start_time:
            return canvas

        elapsed = time.time() - self.shot_start_time
        progress = min(elapsed / self.shot_duration, 1.0)

        start = np.array([640, 305])
        target = np.array(self.current_shot["target"])

        current = start + (target - start) * progress
        ball_x, ball_y = int(current[0]), int(current[1])

        target_x, target_y = self.current_shot["target"]

        # Trajectory
        cv2.line(canvas, tuple(start), (target_x, target_y), (0, 240, 255), 4)

        # Target glow
        cv2.circle(canvas, (target_x, target_y), 42, (0, 240, 255), 3)
        cv2.circle(canvas, (target_x, target_y), 60, (0, 180, 255), 1)

        # Ball
        radius = int(13 + progress * 12)
        cv2.circle(canvas, (ball_x, ball_y), radius, (255, 255, 255), -1)
        cv2.circle(canvas, (ball_x, ball_y), radius, (20, 20, 20), 2)

        # Direction text
        self._put_text(
            canvas,
            self.current_shot["name"],
            target_x + 55,
            target_y + 5,
            0.8,
            (0, 240, 255),
            3,
        )

        return canvas

    def _draw_camera_inset(self, canvas, camera_frame, confidence):
        inset_x1, inset_y1 = 880, 35
        inset_w, inset_h = 360, 210

        camera = cv2.resize(camera_frame, (inset_w, inset_h))
        canvas[inset_y1:inset_y1 + inset_h, inset_x1:inset_x1 + inset_w] = camera

        cv2.rectangle(
            canvas,
            (inset_x1, inset_y1),
            (inset_x1 + inset_w, inset_y1 + inset_h),
            (60, 255, 120),
            3,
        )

        cv2.rectangle(canvas, (inset_x1 + 10, inset_y1 + 10), (inset_x1 + 82, inset_y1 + 38), (20, 20, 20), -1)
        cv2.circle(canvas, (inset_x1 + 25, inset_y1 + 24), 7, (60, 255, 120), -1)
        self._put_text(canvas, "LIVE", inset_x1 + 38, inset_y1 + 31, 0.55, (255, 255, 255), 2)

        match_pct = int(confidence * 100)
        cv2.rectangle(canvas, (inset_x1 + 115, inset_y1 + inset_h - 36), (inset_x1 + inset_w - 15, inset_y1 + inset_h - 5), (10, 35, 25), -1)
        self._put_text(canvas, f"POSE MATCH {match_pct}%", inset_x1 + 135, inset_y1 + inset_h - 13, 0.55, (60, 255, 120), 2)

        return canvas

    def _draw_bottom_hud(self, canvas):
        # Timer
        canvas = self._draw_panel(canvas, 35, 610, 235, 700)
        remaining = self.shot_duration
        if self.phase == "active" and self.shot_start_time:
            remaining = max(self.shot_duration - (time.time() - self.shot_start_time), 0)

        self._put_text(canvas, "TIME LEFT", 60, 638, 0.55, (100, 255, 100), 2)
        self._put_text(canvas, f"{remaining:04.2f}", 60, 685, 1.2, (255, 255, 255), 3)

        # Mini goal
        canvas = self._draw_panel(canvas, 260, 610, 430, 700)
        self._put_text(canvas, "NEXT SHOT", 295, 638, 0.5, (255, 255, 255), 2)
        cv2.rectangle(canvas, (295, 650), (395, 690), (255, 255, 255), 2)

        if self.current_shot:
            rx, ry = self.current_shot["mini_target"]
            tx = int(295 + rx * 100)
            ty = int(650 + ry * 40)
            cv2.rectangle(canvas, (tx - 9, ty - 9), (tx + 9, ty + 9), (0, 255, 255), -1)

        # Saves panel
        canvas = self._draw_panel(canvas, 1015, 610, 1240, 700)
        save_rate = 0
        if self.attempts > 0:
            save_rate = round((self.saves / self.attempts) * 100)

        self._put_text(canvas, "SAVES", 1040, 642, 0.6, (100, 255, 100), 2)
        self._put_text(canvas, f"{self.saves} / {self.attempts}", 1040, 685, 1.0, (255, 255, 255), 3)
        self._put_text(canvas, f"{save_rate}%", 1160, 675, 0.8, (0, 255, 255), 2)

        return canvas

    def _draw_training_tip(self, canvas):
        canvas = self._draw_panel(canvas, 980, 500, 1240, 580)
        self._put_text(canvas, "TRAINING TIP", 1005, 528, 0.55, (100, 255, 100), 2)
        self._put_text(canvas, "React after the shot cue.", 1005, 558, 0.52, (255, 255, 255), 1)
        return canvas

    def _draw_center_instruction(self, canvas):
        if self.current_shot and self.phase == "active":
            canvas = self._draw_panel(canvas, 510, 110, 770, 170, alpha=0.82)
            self._put_text(
                canvas,
                f"SAVE {self.current_shot['name']}",
                555,
                150,
                0.95,
                (0, 255, 255),
                3,
            )
        elif self.phase == "reset":
            canvas = self._draw_panel(canvas, 510, 110, 770, 170, alpha=0.82)
            self._put_text(canvas, "BACK TO CENTRE", 538, 150, 0.85, (255, 255, 255), 3)
        else:
            canvas = self._draw_panel(canvas, 525, 110, 755, 170, alpha=0.82)
            self._put_text(canvas, "FOCUS. REACT. SAVE.", 545, 148, 0.65, (255, 255, 255), 2)

        return canvas

    def _draw_feedback(self, canvas):
        if not self.feedback_message:
            return canvas

        overlay = canvas.copy()
        cv2.rectangle(overlay, (425, 290), (855, 410), (0, 0, 0), -1)
        canvas = cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0)

        self._put_text(canvas, self.feedback_message, 495, 365, 1.45, self.feedback_color, 4)

        return canvas

    def _draw_waiting_screen(self, canvas, status):
        canvas = self._draw_panel(canvas, 405, 270, 875, 430, alpha=0.85)
        self._put_text(canvas, "GET INTO POSITION", 455, 335, 1.0, (255, 255, 255), 3)
        self._put_text(canvas, status, 485, 385, 0.75, (0, 255, 255), 2)
        return canvas

    def _draw_game_over(self, canvas):
        canvas = self._draw_panel(canvas, 380, 190, 900, 530, alpha=0.9)

        save_rate = 0
        if self.attempts > 0:
            save_rate = round((self.saves / self.attempts) * 100, 1)

        self._put_text(canvas, "GAME OVER", 515, 255, 1.4, (255, 255, 255), 4)

        stats = [
            f"Final Score: {self.score}",
            f"Saves: {self.saves}/{self.attempts}",
            f"Save Rate: {save_rate}%",
            f"Best Streak: {self.best_streak}",
            f"Difficulty: {self.difficulty}",
            "Press R to restart",
            "Press Q to quit",
        ]

        y = 315
        for stat in stats:
            self._put_text(canvas, stat, 500, y, 0.7, (0, 255, 255), 2)
            y += 36

        return canvas

    def _update_difficulty(self):
        if self.attempts < 7:
            self.difficulty = "Beginner"
            self.shot_duration = 1.8
        elif self.attempts < 14:
            self.difficulty = "Intermediate"
            self.shot_duration = 1.4
        else:
            self.difficulty = "Advanced"
            self.shot_duration = 1.1

    def _start_new_shot(self):
        self._update_difficulty()
        self.current_shot = random.choice(self.shot_types)
        self.shot_start_time = time.time()
        self.phase = "active"
        self.ready_for_save = False

    def _calculate_points(self, reaction_time):
        if reaction_time < 0.6:
            base_points = 100
        elif reaction_time < 1.0:
            base_points = 70
        else:
            base_points = 40

        difficulty_bonus = {
            "Beginner": 0,
            "Intermediate": 20,
            "Advanced": 40,
        }.get(self.difficulty, 0)

        streak_bonus = self.streak * 5

        return base_points + difficulty_bonus + streak_bonus

    def _log_attempt(self, player_action, result, reaction_time="", points=0):
        if not self.logger or not self.current_shot:
            return

        self.logger.log_shot(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "shot_number": self.attempts,
                "shot_name": self.current_shot["name"],
                "required_action": self.current_shot["required_action"],
                "player_action": player_action,
                "result": result,
                "reaction_time": reaction_time,
                "points": points,
                "streak": self.streak,
                "score": self.score,
                "difficulty": self.difficulty,
            }
        )

    def _register_save(self, player_action, reaction_time):
        self.attempts += 1
        self.saves += 1
        self.streak += 1
        self.best_streak = max(self.best_streak, self.streak)

        points = self._calculate_points(reaction_time)
        self.score += points

        self._log_attempt(
            player_action=player_action,
            result="save",
            reaction_time=round(reaction_time, 3),
            points=points,
        )

        self.feedback_message = f"SAVE! +{points}"
        self.feedback_color = (70, 255, 120)
        self.feedback_start_time = time.time()
        self.phase = "feedback"

    def _register_miss(self, player_action):
        self.attempts += 1
        self.streak = 0

        self._log_attempt(
            player_action=player_action,
            result="miss",
            reaction_time="",
            points=0,
        )

        self.feedback_message = "MISS!"
        self.feedback_color = (80, 80, 255)
        self.feedback_start_time = time.time()
        self.phase = "feedback"

    def reset(self):
        old_logger = self.logger
        self.__init__(total_shots=self.total_shots, logger=old_logger)

    def update(self, camera_frame, current_action, status, confidence=0.0):
        canvas = self._create_background()

        canvas = self._draw_brand(canvas)
        canvas = self._draw_score_hud(canvas)
        canvas = self._draw_round_progress(canvas)
        canvas = self._draw_action_panel(canvas)
        canvas = self._draw_keeper_avatar(canvas)
        canvas = self._draw_training_tip(canvas)

        blocked_states = ["calibrating", "no_player", "incomplete_pose"]

        if current_action in blocked_states:
            canvas = self._draw_waiting_screen(canvas, status)
            canvas = self._draw_camera_inset(canvas, camera_frame, confidence)
            return canvas

        if self.game_over:
            canvas = self._draw_game_over(canvas)
            canvas = self._draw_camera_inset(canvas, camera_frame, confidence)
            return canvas

        if self.attempts >= self.total_shots:
            self.game_over = True
            canvas = self._draw_game_over(canvas)
            canvas = self._draw_camera_inset(canvas, camera_frame, confidence)
            return canvas

        if self.phase == "ready":
            self._start_new_shot()

        if self.phase == "active":
            canvas = self._draw_ball_and_target(canvas)

            required_action = self.current_shot["required_action"]
            elapsed = time.time() - self.shot_start_time

            if current_action != required_action:
                self.ready_for_save = True

            if current_action == required_action and self.ready_for_save:
                self._register_save(
                    player_action=current_action,
                    reaction_time=elapsed,
                )

            elif elapsed >= self.shot_duration:
                self._register_miss(player_action=current_action)

        elif self.phase == "feedback":
            canvas = self._draw_feedback(canvas)

            if time.time() - self.feedback_start_time >= self.feedback_duration:
                self.current_shot = None
                self.feedback_message = ""
                self.phase = "reset"
                self.reset_start_time = time.time()
                self.idle_frames = 0

        elif self.phase == "reset":
            self.idle_frames = self.idle_frames + 1 if current_action == "idle" else 0
            waited = time.time() - self.reset_start_time
            if self.idle_frames >= self.idle_frames_needed or waited >= self.reset_timeout:
                self.phase = "ready"

        canvas = self._draw_center_instruction(canvas)
        canvas = self._draw_bottom_hud(canvas)
        canvas = self._draw_camera_inset(canvas, camera_frame, confidence)

        return canvas