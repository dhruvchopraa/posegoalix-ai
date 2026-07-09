import random
import time
import cv2


class GoalkeeperMode:
    def __init__(self, total_shots=20):
        self.total_shots = total_shots

        self.score = 0
        self.saves = 0
        self.attempts = 0
        self.streak = 0
        self.best_streak = 0

        self.phase = "ready"
        self.current_shot = None

        self.shot_start_time = None
        self.feedback_start_time = None
        self.feedback_message = ""
        self.feedback_color = (255, 255, 255)

        self.shot_duration = 1.6
        self.feedback_duration = 1.0

        self.game_over = False

        self.shot_types = [
            {
                "name": "LEFT",
                "required_action": "left_save",
                "target_ratio": (0.25, 0.55),
            },
            {
                "name": "RIGHT",
                "required_action": "right_save",
                "target_ratio": (0.75, 0.55),
            },
            {
                "name": "HIGH",
                "required_action": "high_save",
                "target_ratio": (0.50, 0.25),
            },
            {
                "name": "LOW",
                "required_action": "low_save",
                "target_ratio": (0.50, 0.80),
            },
        ]

    def _start_new_shot(self):
        self.current_shot = random.choice(self.shot_types)
        self.shot_start_time = time.time()
        self.phase = "active"

    def _register_save(self, reaction_time):
        self.attempts += 1
        self.saves += 1
        self.streak += 1
        self.best_streak = max(self.best_streak, self.streak)

        if reaction_time < 0.6:
            points = 100
        elif reaction_time < 1.0:
            points = 70
        else:
            points = 40

        streak_bonus = self.streak * 5
        self.score += points + streak_bonus

        self.feedback_message = f"SAVE! +{points + streak_bonus}"
        self.feedback_color = (0, 255, 0)
        self.feedback_start_time = time.time()
        self.phase = "feedback"

    def _register_miss(self):
        self.attempts += 1
        self.streak = 0

        self.feedback_message = "MISS!"
        self.feedback_color = (0, 0, 255)
        self.feedback_start_time = time.time()
        self.phase = "feedback"

    def _draw_goal(self, frame):
        height, width, _ = frame.shape

        goal_left = int(width * 0.15)
        goal_right = int(width * 0.85)
        goal_top = int(height * 0.18)
        goal_bottom = int(height * 0.88)

        cv2.rectangle(
            frame,
            (goal_left, goal_top),
            (goal_right, goal_bottom),
            (255, 255, 255),
            3,
        )

        cv2.line(
            frame,
            (int(width * 0.50), goal_top),
            (int(width * 0.50), goal_bottom),
            (120, 120, 120),
            1,
        )

        cv2.line(
            frame,
            (goal_left, int(height * 0.53)),
            (goal_right, int(height * 0.53)),
            (120, 120, 120),
            1,
        )

        return frame

    def _draw_ball(self, frame):
        if not self.current_shot or not self.shot_start_time:
            return frame

        height, width, _ = frame.shape

        elapsed = time.time() - self.shot_start_time
        progress = min(elapsed / self.shot_duration, 1.0)

        start_x = int(width * 0.50)
        start_y = int(height * 0.10)

        target_x = int(width * self.current_shot["target_ratio"][0])
        target_y = int(height * self.current_shot["target_ratio"][1])

        ball_x = int(start_x + (target_x - start_x) * progress)
        ball_y = int(start_y + (target_y - start_y) * progress)

        radius = int(16 + progress * 12)

        cv2.circle(frame, (ball_x, ball_y), radius, (255, 255, 255), -1)
        cv2.circle(frame, (ball_x, ball_y), radius, (0, 0, 0), 2)

        return frame

    def _draw_ui(self, frame, current_action):
        height, width, _ = frame.shape

        cv2.putText(
            frame,
            f"Score: {self.score}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        cv2.putText(
            frame,
            f"Saves: {self.saves}/{self.attempts}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        cv2.putText(
            frame,
            f"Streak: {self.streak}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        cv2.putText(
            frame,
            f"Action: {current_action}",
            (20, height - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )

        if self.current_shot and self.phase == "active":
            instruction = f"SAVE {self.current_shot['name']}"

            cv2.putText(
                frame,
                instruction,
                (int(width * 0.34), 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 255, 255),
                3,
            )

        return frame

    def _draw_feedback(self, frame):
        if not self.feedback_message:
            return frame

        height, width, _ = frame.shape

        cv2.putText(
            frame,
            self.feedback_message,
            (int(width * 0.38), int(height * 0.50)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            self.feedback_color,
            4,
        )

        return frame

    def _draw_waiting_screen(self, frame, status):
        height, width, _ = frame.shape

        cv2.putText(
            frame,
            "Get into position",
            (int(width * 0.28), int(height * 0.45)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (255, 255, 255),
            3,
        )

        cv2.putText(
            frame,
            status,
            (int(width * 0.25), int(height * 0.53)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )

        return frame

    def _draw_game_over(self, frame):
        height, width, _ = frame.shape

        save_percentage = 0
        if self.attempts > 0:
            save_percentage = round((self.saves / self.attempts) * 100, 1)

        cv2.rectangle(
            frame,
            (int(width * 0.18), int(height * 0.20)),
            (int(width * 0.82), int(height * 0.78)),
            (0, 0, 0),
            -1,
        )

        cv2.putText(
            frame,
            "GAME OVER",
            (int(width * 0.33), int(height * 0.32)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.3,
            (255, 255, 255),
            3,
        )

        stats = [
            f"Final Score: {self.score}",
            f"Saves: {self.saves}/{self.attempts}",
            f"Save Rate: {save_percentage}%",
            f"Best Streak: {self.best_streak}",
            "Press R to restart",
            "Press Q to quit",
        ]

        y = int(height * 0.42)

        for stat in stats:
            cv2.putText(
                frame,
                stat,
                (int(width * 0.32), y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )
            y += 40

        return frame

    def reset(self):
        self.__init__(total_shots=self.total_shots)

    def update(self, frame, current_action, status):
        frame = self._draw_goal(frame)

        blocked_states = ["calibrating", "no_player", "incomplete_pose"]

        if current_action in blocked_states:
            return self._draw_waiting_screen(frame, status)

        if self.game_over:
            return self._draw_game_over(frame)

        if self.attempts >= self.total_shots:
            self.game_over = True
            return self._draw_game_over(frame)

        if self.phase == "ready":
            self._start_new_shot()

        if self.phase == "active":
            frame = self._draw_ball(frame)

            required_action = self.current_shot["required_action"]
            elapsed = time.time() - self.shot_start_time

            if current_action == required_action:
                self._register_save(reaction_time=elapsed)

            elif elapsed >= self.shot_duration:
                self._register_miss()

        elif self.phase == "feedback":
            frame = self._draw_feedback(frame)

            if time.time() - self.feedback_start_time >= self.feedback_duration:
                self.current_shot = None
                self.feedback_message = ""
                self.phase = "ready"

        frame = self._draw_ui(frame, current_action)

        return frame