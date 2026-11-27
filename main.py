import argparse
import random
import time
import cv2
import numpy as np


class SimonCVGame:
    def __init__(
        self,
        width=960,
        height=540,
        step_duration=1.15,
        gap_duration=0.45,
        hold_duration=0.75,
        step_cooldown=0.80,
    ):
        self.width = width
        self.height = height
        self.step_duration = step_duration
        self.gap_duration = gap_duration
        self.hold_duration = hold_duration
        self.step_cooldown = step_cooldown
        self.colors = [
            ("RED", (0, 0, 220), (80, 80, 255)),
            ("GREEN", (0, 180, 0), (80, 255, 80)),
            ("BLUE", (220, 0, 0), (255, 100, 100)),
            ("YELLOW", (0, 200, 220), (90, 255, 255)),
        ]
        self.reset_game()

    def reset_game(self):
        self.sequence = []
        self.player_idx = 0
        self.state = "SHOW_SEQ"  # SHOW_SEQ | PLAYER_TURN | GAME_OVER
        self.show_step = 0
        self.phase_start = time.time()
        self.showing_highlight = True
        self.active_zone = None
        self.hold_start = None
        self.last_accepted_zone = None
        self.cooldown_until = 0.0
        self.add_round()

    def add_round(self):
        self.sequence.append(random.randint(0, 3))
        self.player_idx = 0
        self.state = "SHOW_SEQ"
        self.show_step = 0
        self.phase_start = time.time()
        self.showing_highlight = True
        self.cooldown_until = time.time() + 0.9

    def get_zones(self):
        hw, hh = self.width // 2, self.height // 2
        return [
            (0, 0, hw, hh),
            (hw, 0, self.width, hh),
            (0, hh, hw, self.height),
            (hw, hh, self.width, self.height),
        ]

    def preprocess(self, frame):
        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (self.width, self.height))
        blurred = cv2.GaussianBlur(frame, (11, 11), 0)
        return frame, blurred

    def detect_zone_by_motion(self, prev_gray, curr_gray, zones):
        if prev_gray is None:
            return None

        diff = cv2.absdiff(prev_gray, curr_gray)
        _, thresh = cv2.threshold(diff, 28, 255, cv2.THRESH_BINARY)
        thresh = cv2.dilate(thresh, None, iterations=2)

        zone_scores = []
        for idx, (x1, y1, x2, y2) in enumerate(zones):
            roi = thresh[y1:y2, x1:x2]
            active_pixels = cv2.countNonZero(roi)
            zone_scores.append((active_pixels, idx))

        best_pixels, best_idx = max(zone_scores, key=lambda item: item[0])
        if best_pixels > 2500:
            return best_idx
        return None

    def update(self, detected_zone):
        now = time.time()

        if self.state == "SHOW_SEQ":
            elapsed = now - self.phase_start

            if self.showing_highlight and elapsed >= self.step_duration:
                self.showing_highlight = False
                self.phase_start = now
            elif not self.showing_highlight and elapsed >= self.gap_duration:
                self.show_step += 1
                if self.show_step >= len(self.sequence):
                    self.state = "PLAYER_TURN"
                    self.hold_start = None
                    self.cooldown_until = now + 0.6
                else:
                    self.showing_highlight = True
                    self.phase_start = now

        elif self.state == "PLAYER_TURN":
            if now < self.cooldown_until:
                self.hold_start = None
                return

            if detected_zone is not None:
                if detected_zone != self.active_zone:
                    self.active_zone = detected_zone
                    self.hold_start = now
                elif self.hold_start is not None and (now - self.hold_start) >= self.hold_duration:
                    expected = self.sequence[self.player_idx]
                    self.last_accepted_zone = detected_zone
                    self.hold_start = None
                    self.cooldown_until = now + self.step_cooldown

                    if detected_zone == expected:
                        self.player_idx += 1
                        if self.player_idx >= len(self.sequence):
                            self.add_round()
                    else:
                        self.state = "GAME_OVER"
            else:
                self.active_zone = None
                self.hold_start = None

    def draw_ui(self, canvas, zones, detected_zone):
        overlay = canvas.copy()
        highlight_idx = None

        if self.state == "SHOW_SEQ" and self.showing_highlight and self.show_step < len(self.sequence):
            highlight_idx = self.sequence[self.show_step]
        elif self.state == "PLAYER_TURN" and detected_zone is not None:
            highlight_idx = detected_zone

        for idx, (x1, y1, x2, y2) in enumerate(zones):
            name, base_col, bright_col = self.colors[idx]
            color = bright_col if idx == highlight_idx else base_col
            alpha = 0.55 if idx == highlight_idx else 0.28

            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            cv2.addWeighted(overlay, alpha, canvas, 1 - alpha, 0, canvas)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 255, 255), 2)

            cv2.putText(
                canvas,
                f"{idx + 1}: {name}",
                (x1 + 20, y1 + 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2,
            )

        cv2.rectangle(canvas, (0, 0), (self.width, 45), (25, 25, 25), -1)
        level = len(self.sequence)
        progress = f"{self.player_idx}/{level}"

        if self.state == "SHOW_SEQ":
            status = f"Poziom {level} | Patrz i zapamietaj sekwencje"
        elif self.state == "PLAYER_TURN":
            status = f"Poziom {level} | Twoja kolej ({progress}) - przytrzymaj ruch w polu"
        else:
            status = f"KONIEC GRY! Osiagniety poziom: {level} | Nacisnij [R] aby zagrac ponownie"

        cv2.putText(
            canvas,
            status,
            (15, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (240, 240, 240),
            2,
        )

    def run(self, camera_index=1):
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError("Nie udalo sie otworzyc kamery.")

        zones = self.get_zones()
        prev_gray = None

        while True:
            ret, raw_frame = cap.read()
            if not ret:
                break

            display_frame, blurred = self.preprocess(raw_frame)
            curr_gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)

            detected_zone = self.detect_zone_by_motion(prev_gray, curr_gray, zones)
            self.update(detected_zone)
            self.draw_ui(display_frame, zones, detected_zone)

            cv2.imshow("Simon Says - Computer Vision Edition", display_frame)
            prev_gray = curr_gray

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                self.reset_game()

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simon Says - Computer Vision Edition")
    parser.add_argument(
        "--camera",
        type=int,
        default=1,
        help="Indeks kamery (domyslnie 1 dla wbudowanej kamery)",
    )
    args = parser.parse_args()

    SimonCVGame().run(camera_index=args.camera)
