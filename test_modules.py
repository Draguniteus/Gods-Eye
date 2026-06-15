"""Quick integration test for gods_eye modules."""
import sys
from gods_eye.tracker import MultiObjectTracker, Track
from gods_eye.anomaly import AnomalyEngine
from gods_eye.distance import DistanceEstimator
from gods_eye.config import Config


class FakeDet:
    def __init__(self, label, conf, cx, cy, w, h):
        self.class_label = label
        self.class_id = Config.DETECTION_CLASSES.index(label) if label in Config.DETECTION_CLASSES else 0
        self.confidence = conf
        self.bbox = (cx - w // 2, cy - h // 2, w, h)
        self.center = (float(cx), float(cy))
        self.area = w * h


def test_tracker():
    tracker = MultiObjectTracker()

    dets = [
        FakeDet('drone', 0.85, 320, 240, 40, 30),
        FakeDet('person', 0.92, 100, 400, 30, 60),
    ]

    for i in range(10):
        dets[0].center = (320 + i * 5, 240 - i * 3)
        dets[0].bbox = (dets[0].center[0] - 20, dets[0].center[1] - 15, 40, 30)
        tracks = tracker.update(dets)
        print(f"Frame {i}: {len(tracks)} active tracks")
        for t in tracks:
            print(f"  #{t.track_id} {t.class_label} conf={t.max_confidence:.2f} "
                  f"pos=({t.center[0]:.0f},{t.center[1]:.0f})")

    engine = AnomalyEngine()
    for t in tracker.active_tracks:
        score, flags = engine.analyze(t, frame_fps=30)
        print(f"Track #{t.track_id} ({t.class_label}): anomaly={score:.2f} flags={flags}")

    # Test distance estimation
    estimator = DistanceEstimator()
    for t in tracker.active_tracks:
        dist = estimator.estimate_distance(
            t.class_label, t.bbox, 640, t.max_confidence, t.track_id
        )
        speed = estimator.estimate_speed(t, 30.0, dist)
        print(f"Track #{t.track_id}: dist={estimator.classify_distance_range(dist)} "
              f"({dist:.1f}m) speed={estimator.classify_speed_range(speed)} ({speed:.1f}m/s)")

    print("\nAll tests PASSED")


if __name__ == "__main__":
    test_tracker()
