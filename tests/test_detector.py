"""Tests for HeuristicClassifier."""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from gods_eye.detector import HeuristicClassifier


class TestHeuristicClassifier:
    def setup_method(self):
        self.classifier = HeuristicClassifier()

    def test_small_high_object_is_aerial(self):
        """Small object high in frame → aerial class."""
        label = self.classifier.classify(
            bbox=(300, 20, 30, 30),  # small, near top
            frame_h=480,
            conf=0.7,
        )
        assert label in ("drone", "helicopter")  # Either aerial class is valid

    def test_elongated_high_object_is_airplane(self):
        """Long thin object high in frame → airplane."""
        label = self.classifier.classify(
            bbox=(200, 30, 120, 10),  # very elongated horizontally
            frame_h=480,
            conf=0.6,
        )
        assert label == "airplane"

    def test_tall_narrow_high_object_is_aerial(self):
        """Tall narrow object high in frame → aerial class."""
        label = self.classifier.classify(
            bbox=(300, 40, 15, 50),  # tall and narrow
            frame_h=480,
            conf=0.5,
        )
        assert label in ("balloon", "kite")  # Either aerial class is valid

    def test_square_medium_high_is_helicopter(self):
        """Roughly square medium object in upper frame → helicopter."""
        label = self.classifier.classify(
            bbox=(280, 80, 50, 45),  # roughly square
            frame_h=480,
            conf=0.7,
        )
        assert label == "helicopter"

    def test_large_bottom_object_is_truck(self):
        """Large object near bottom → truck."""
        label = self.classifier.classify(
            bbox=(200, 380, 200, 100),  # large, near bottom
            frame_h=480,
            conf=0.9,
        )
        assert label == "truck"

    def test_unknown_fallback(self):
        """Ambiguous object → unknown."""
        label = self.classifier.classify(
            bbox=(300, 240, 40, 40),  # middle of frame, medium size
            frame_h=480,
            conf=0.5,
        )
        assert label == "unknown"
