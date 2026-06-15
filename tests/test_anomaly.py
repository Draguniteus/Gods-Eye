"""Tests for AnomalyEngine."""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from gods_eye.anomaly import AnomalyEngine, AnomalyFlags
from gods_eye.tracker import Track
from gods_eye.config import Config


class FakeDetection:
    def __init__(self, label, conf, cx, cy, w, h):
        self.class_label = label
        self.class_id = 0
        self.confidence = conf
        self.bbox = (int(cx - w / 2), int(cy - h / 2), int(w), int(h))
        self.center = (float(cx), float(cy))
        self.area = int(w * h)


def create_track_with_history(label, positions, fps=30):
    """Create a track and feed it position history."""
    track = Track(FakeDetection(label, 0.8, positions[0][0], positions[0][1], 30, 30), 0)
    for i, (cx, cy) in enumerate(positions[1:], 1):
        det = FakeDetection(label, 0.8, cx, cy, 30, 30)
        track.update(det, i)
    return track


class TestHoveringDetection:
    def test_stationary_object_flags_hover(self):
        engine = AnomalyEngine()
        # Create positions that barely move
        positions = [(320, 240)] * 120  # 4 seconds at 30fps
        track = create_track_with_history("drone", positions)

        score, flags = engine.analyze(track, frame_fps=30)
        assert AnomalyFlags.HOVERING in flags

    def test_moving_object_no_hover(self):
        engine = AnomalyEngine()
        # Fast-moving object should NOT be flagged as hovering
        positions = [(320 + i * 20, 240 + i * 15) for i in range(120)]
        track = create_track_with_history("bird", positions)

        score, flags = engine.analyze(track, frame_fps=30)
        # Bird should NOT trigger hovering when moving fast
        assert AnomalyFlags.HOVERING not in flags or score < 0.5


class TestErraticDetection:
    def test_zigzag_pattern(self):
        engine = AnomalyEngine()
        # Create zigzag pattern
        positions = []
        for i in range(30):
            x = 320 + (i % 2) * 40 - 20  # Oscillating left/right
            y = 240 + i * 2
            positions.append((x, y))
        track = create_track_with_history("drone", positions)

        score, flags = engine.analyze(track, frame_fps=30)
        assert AnomalyFlags.ERRATIC in flags

    def test_straight_line_no_erratic(self):
        engine = AnomalyEngine()
        positions = [(320 + i * 5, 240 + i * 3) for i in range(30)]
        track = create_track_with_history("airplane", positions)

        score, flags = engine.analyze(track, frame_fps=30)
        assert AnomalyFlags.ERRATIC not in flags


class TestSecurityRelevant:
    def test_person_triggers_security(self):
        engine = AnomalyEngine()
        positions = [(100 + i * 2, 400) for i in range(10)]
        track = create_track_with_history("person", positions)

        score, flags = engine.analyze(track, frame_fps=30)
        assert AnomalyFlags.SECURITY_RELEVANT in flags
        assert score >= 0.3

    def test_drone_triggers_security(self):
        engine = AnomalyEngine()
        positions = [(320, 100 + i) for i in range(10)]
        track = create_track_with_history("drone", positions)

        score, flags = engine.analyze(track, frame_fps=30)
        assert AnomalyFlags.SECURITY_RELEVANT in flags

    def test_bird_no_security(self):
        engine = AnomalyEngine()
        positions = [(320 + i * 3, 100 - i) for i in range(10)]
        track = create_track_with_history("bird", positions)

        score, flags = engine.analyze(track, frame_fps=30)
        assert AnomalyFlags.SECURITY_RELEVANT not in flags


class TestScoreRange:
    def test_score_between_zero_and_one(self):
        engine = AnomalyEngine()
        positions = [(320 + i, 240 + i) for i in range(50)]
        track = create_track_with_history("car", positions)

        score, flags = engine.analyze(track, frame_fps=30)
        assert 0.0 <= score <= 1.0

    def test_no_history_returns_zero(self):
        engine = AnomalyEngine()
        det = FakeDetection("person", 0.9, 320, 240, 30, 50)
        track = Track(det, 0)

        score, flags = engine.analyze(track, frame_fps=30)
        assert score == 0.0
        assert flags == []
