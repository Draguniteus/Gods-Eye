"""Tests for DistanceEstimator."""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from gods_eye.distance import DistanceEstimator


class TestDistanceEstimation:
    def setup_method(self):
        self.estimator = DistanceEstimator(camera_fov_degrees=60.0)

    def test_person_at_known_distance(self):
        """Person (1.7m tall) at ~10m should appear ~100px tall in 640px 60° FOV."""
        # Simulate: person filling ~100px height in 480px frame
        dist = self.estimator.estimate_distance(
            class_label="person",
            bbox=(300, 200, 60, 100),  # 60px wide, 100px tall
            frame_width=640,
            confidence=0.9,
        )
        assert dist is not None
        assert 5 < dist < 30  # Should be roughly 10-15m

    def test_confidence_below_threshold(self):
        dist = self.estimator.estimate_distance(
            class_label="person",
            bbox=(300, 200, 60, 100),
            frame_width=640,
            confidence=0.1,  # Below min threshold
        )
        assert dist is None

    def test_unknown_class_no_estimate(self):
        dist = self.estimator.estimate_distance(
            class_label="not_in_list",
            bbox=(300, 200, 60, 100),
            frame_width=640,
            confidence=0.9,
        )
        assert dist is None

    def test_larger_object_further_away(self):
        """Car should appear larger than person at same distance."""
        car_dist = self.estimator.estimate_distance(
            class_label="car",
            bbox=(300, 200, 120, 60),
            frame_width=640,
            confidence=0.9,
        )
        person_dist = self.estimator.estimate_distance(
            class_label="person",
            bbox=(300, 200, 120, 60),  # Same bbox
            frame_width=640,
            confidence=0.9,
        )
        # Car is larger (4.5m vs 1.7m), so same apparent size = further away
        assert car_dist > person_dist

    def test_smoothing_applied(self):
        """Distance should smooth across multiple calls for same track."""
        d1 = self.estimator.estimate_distance("car", (0, 0, 100, 50), 640, 0.9, track_id=1)
        d2 = self.estimator.estimate_distance("car", (0, 0, 100, 50), 640, 0.9, track_id=1)

        # With smoothing, values should converge
        assert d1 is not None
        assert d2 is not None
        assert abs(d2 - d1) < abs(d1 * 0.5)  # Smoothed change should be small


class TestSpeedEstimation:
    def setup_method(self):
        self.estimator = DistanceEstimator()

    def test_stationary_object_zero_speed(self):
        """Zero pixel velocity = zero real speed."""
        class FakeTrack:
            speed = 0.0
            def __init__(self): pass

        speed = self.estimator.estimate_speed(FakeTrack(), 30.0, 10.0)
        assert speed is not None
        assert speed < 0.1


class TestClassification:
    def setup_method(self):
        self.estimator = DistanceEstimator()

    def test_distance_ranges(self):
        assert self.estimator.classify_distance_range(None) == "N/A"
        assert self.estimator.classify_distance_range(2) == "VERY CLOSE"
        assert self.estimator.classify_distance_range(15) == "CLOSE"
        assert self.estimator.classify_distance_range(50) == "MEDIUM"
        assert self.estimator.classify_distance_range(200) == "FAR"
        assert self.estimator.classify_distance_range(1000) == "VERY FAR"
        assert self.estimator.classify_distance_range(5000) == "EXTREME"

    def test_speed_ranges(self):
        assert self.estimator.classify_speed_range(None) == "N/A"
        assert self.estimator.classify_speed_range(0.5) == "STATIONARY"
        assert self.estimator.classify_speed_range(3) == "SLOW"
        assert self.estimator.classify_speed_range(15) == "MODERATE"
        assert self.estimator.classify_speed_range(40) == "FAST"
        assert self.estimator.classify_speed_range(150) == "VERY FAST"
        assert self.estimator.classify_speed_range(500) == "EXTREME"
