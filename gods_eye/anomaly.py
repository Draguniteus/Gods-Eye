"""
anomaly.py — Gods-Eye Anomaly/Behavior Detection Engine

Analyzes tracked object trajectories for unusual behavior patterns:
- Hovering, erratic movement, impossible acceleration
- Loitering, fast approach, stationary anomalies
"""

import math
import time
from typing import Optional

from gods_eye.config import Config


class AnomalyFlags:
    """Known anomaly types."""
    HOVERING = "hovering"
    ERRATIC = "erratic"
    IMPOSSIBLE_ACCEL = "impossible_accel"
    LOITERING = "loitering"
    FAST_APPROACH = "fast_approach"
    STATIONARY = "stationary"
    AERIAL_UNKNOWN = "aerial_unknown"
    SECURITY_RELEVANT = "security_relevant"


class AnomalyEngine:
    """Behavior analysis engine for tracked objects."""

    def analyze(
        self,
        track: "Track",
        frame_fps: float = 30.0,
        frame_w: int = 640,
        frame_h: int = 480,
    ) -> tuple[float, list[str]]:
        """
        Analyze a track for anomalies.
        Returns (anomaly_score, list_of_flag_names).
        Score is 0.0 (normal) to 1.0 (highly anomalous).
        """
        score = 0.0
        flags = []

        if len(track.history) < 2:
            return 0.0, []

        # Run all detectors
        hover_score, hover_flag = self._check_hover(track, frame_fps)
        erratic_score, erratic_flag = self._check_erratic(track, frame_fps)
        accel_score, accel_flag = self._check_acceleration(track, frame_fps)
        loiter_score, loiter_flag = self._check_loitering(track, frame_fps)
        approach_score, approach_flag = self._check_fast_approach(track, frame_h)
        stationary_score, stationary_flag = self._check_stationary(track, frame_fps)
        aerial_score, aerial_flag = self._check_aerial_unknown(track)
        security_score, security_flag = self._check_security_relevant(track)

        # Collect results
        detectors = [
            (hover_score, hover_flag),
            (erratic_score, erratic_flag),
            (accel_score, accel_flag),
            (loiter_score, loiter_flag),
            (approach_score, approach_flag),
            (stationary_score, stationary_flag),
            (aerial_score, aerial_flag),
            (security_score, security_flag),
        ]

        for s, f in detectors:
            score = max(score, s)
            if f:
                flags.append(f)

        # Clamp
        score = min(1.0, score)

        return score, flags

    def _check_hover(self, track, fps: float) -> tuple[float, Optional[str]]:
        """Detect hovering: low velocity for extended period."""
        if len(track.history) < int(fps * Config.ANOMALY_HOVER_SECONDS):
            return 0.0, None

        # Check recent velocity
        speed = track.speed
        if speed < Config.ANOMALY_HOVER_VELOCITY and track.is_confirmed:
            duration = (track.last_seen_frame - track.first_seen_frame) / fps
            if duration >= Config.ANOMALY_HOVER_SECONDS:
                # Score increases with duration
                score = min(1.0, duration / (Config.ANOMALY_HOVER_SECONDS * 4))
                return score, AnomalyFlags.HOVERING

        return 0.0, None

    def _check_erratic(self, track, fps: float) -> tuple[float, Optional[str]]:
        """Detect erratic movement: rapid direction changes."""
        window = Config.ANOMALY_ERRATIC_WINDOW
        if len(track.history) < window:
            return 0.0, None

        recent = list(track.history)[-window:]
        direction_changes = 0

        for i in range(2, len(recent)):
            _, x0, y0, _ = recent[i - 2]
            _, x1, y1, _ = recent[i - 1]
            _, x2, y2, _ = recent[i]

            # Direction vectors
            dx1, dy1 = x1 - x0, y1 - y0
            dx2, dy2 = x2 - x1, y2 - y1

            mag1 = math.hypot(dx1, dy1)
            mag2 = math.hypot(dx2, dy2)

            if mag1 < 1.0 or mag2 < 1.0:
                continue

            # Angle between vectors
            dot = dx1 * dx2 + dy1 * dy2
            cos_angle = dot / (mag1 * mag2)
            cos_angle = max(-1.0, min(1.0, cos_angle))
            angle = math.degrees(math.acos(cos_angle))

            if angle > Config.ANOMALY_ERRATIC_ANGLE:
                direction_changes += 1

        change_rate = direction_changes / (window - 2)
        if change_rate > 0.4:
            score = min(1.0, change_rate * 1.5)
            return score, AnomalyFlags.ERRATIC

        return 0.0, None

    def _check_acceleration(self, track, fps: float) -> tuple[float, Optional[str]]:
        """Detect physically impossible acceleration."""
        if len(track.history) < 3:
            return 0.0, None

        recent = list(track.history)[-4:]
        max_accel = 0.0

        for i in range(2, len(recent)):
            _, x0, y0, _ = recent[i - 2]
            _, x1, y1, _ = recent[i - 1]
            _, x2, y2, _ = recent[i]

            # Velocities
            vx1 = (x1 - x0) * fps
            vy1 = (y1 - y0) * fps
            vx2 = (x2 - x1) * fps
            vy2 = (y2 - y1) * fps

            # Acceleration
            ax = (vx2 - vx1) * fps
            ay = (vy2 - vy1) * fps
            accel = math.hypot(ax, ay)
            max_accel = max(max_accel, accel)

        if max_accel > Config.ANOMALY_MAX_ACCEL:
            score = min(1.0, max_accel / (Config.ANOMALY_MAX_ACCEL * 3))
            return score, AnomalyFlags.IMPOSSIBLE_ACCEL

        return 0.0, None

    def _check_loitering(self, track, fps: float) -> tuple[float, Optional[str]]:
        """Detect circular/oscillating path pattern (loitering)."""
        if len(track.history) < 30:
            return 0.0, None

        recent = list(track.history)[-60:]
        positions = [(x, y) for _, x, y, _ in recent]

        # Calculate centroid
        cx = sum(p[0] for p in positions) / len(positions)
        cy = sum(p[1] for p in positions) / len(positions)

        # Check if all positions are within loiter radius
        distances = [math.hypot(p[0] - cx, p[1] - cy) for p in positions]
        max_dist = max(distances)
        avg_dist = sum(distances) / len(distances)

        if max_dist < Config.ANOMALY_LOITER_RADIUS and avg_dist < Config.ANOMALY_LOITER_RADIUS / 2:
            # Object has been staying in a small area for a while
            duration = len(recent) / fps
            if duration > 5.0:
                # Check for circular motion (direction changes)
                turns = self._count_turns(positions)
                if turns >= Config.ANOMALY_LOITER_TURNS:
                    score = min(1.0, duration / 30.0)
                    return score, AnomalyFlags.LOITERING
                else:
                    # Just staying still in area
                    score = min(0.7, duration / 60.0)
                    return score, AnomalyFlags.LOITERING

        return 0.0, None

    def _count_turns(self, positions: list) -> int:
        """Count full 360-degree turns in a path."""
        if len(positions) < 10:
            return 0

        total_angle = 0.0
        for i in range(1, len(positions)):
            dx = positions[i][0] - positions[i - 1][0]
            dy = positions[i][1] - positions[i - 1][1]
            angle = math.atan2(dy, dx)

            if i > 1:
                prev_dx = positions[i - 1][0] - positions[i - 2][0]
                prev_dy = positions[i - 1][1] - positions[i - 2][1]
                prev_angle = math.atan2(prev_dy, prev_dx)

                delta = angle - prev_angle
                # Normalize
                while delta > math.pi:
                    delta -= 2 * math.pi
                while delta < -math.pi:
                    delta += 2 * math.pi
                total_angle += abs(delta)

        return int(total_angle / (2 * math.pi))

    def _check_fast_approach(self, track, frame_h: int) -> tuple[float, Optional[str]]:
        """Detect object rapidly approaching camera (increasing in size/speed)."""
        if len(track.history) < 5:
            return 0.0, None

        speed = track.speed
        if speed > Config.ANOMALY_FAST_APPROACH:
            score = min(1.0, speed / (Config.ANOMALY_FAST_APPROACH * 3))
            return score, AnomalyFlags.FAST_APPROACH

        return 0.0, None

    def _check_stationary(self, track, fps: float) -> tuple[float, Optional[str]]:
        """Detect object that appeared but never moved (surveillance relevance)."""
        if not track.is_confirmed or len(track.history) < int(fps * Config.ANOMALY_STATIONARY_SECONDS):
            return 0.0, None

        speed = track.speed
        if speed < 0.2:
            duration = (track.last_seen_frame - track.first_seen_frame) / fps
            if duration > Config.ANOMALY_STATIONARY_SECONDS:
                score = min(0.9, duration / (Config.ANOMALY_STATIONARY_SECONDS * 3))
                return score, AnomalyFlags.STATIONARY

        return 0.0, None

    def _check_aerial_unknown(self, track) -> tuple[float, Optional[str]]:
        """Flag aerial objects that don't match known classes."""
        if track.class_label in Config.AERIAL_CLASSES:
            return 0.0, None
        # Not aerial, no flag
        return 0.0, None

    def _check_security_relevant(self, track) -> tuple[float, Optional[str]]:
        """Flag security-relevant class detections."""
        if track.class_label in Config.SECURITY_CLASSES:
            return 0.3, AnomalyFlags.SECURITY_RELEVANT
        return 0.0, None
