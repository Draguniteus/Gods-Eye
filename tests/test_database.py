"""Tests for SightingDB."""

import pytest
import os
import tempfile
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from gods_eye.database import SightingDB


class TestSightingDB:
    @pytest.fixture
    def db(self):
        """Create a temporary database for testing."""
        fd, path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        db = SightingDB(db_path=path)
        yield db
        db.close()
        try:
            os.unlink(path)
        except Exception:
            pass

    def test_add_sighting(self, db):
        sid = db.add_sighting(
            class_label="person",
            confidence=0.9,
            bbox=(100, 200, 50, 80),
            center=(125, 240),
        )
        assert sid > 0

    def test_get_recent(self, db):
        # Add some sightings
        for i in range(5):
            db.add_sighting(
                class_label="car",
                confidence=0.8 + i * 0.02,
                bbox=(i * 10, 200, 50, 40),
                center=(i * 10 + 25, 220),
            )

        recent = db.get_recent(limit=3)
        assert len(recent) == 3
        # Most recent first
        assert recent[0]["class_label"] == "car"

    def test_get_by_class(self, db):
        db.add_sighting(class_label="person", confidence=0.9, bbox=(0, 0, 10, 10), center=(5, 5))
        db.add_sighting(class_label="car", confidence=0.8, bbox=(0, 0, 10, 10), center=(5, 5))
        db.add_sighting(class_label="person", confidence=0.85, bbox=(0, 0, 10, 10), center=(5, 5))

        person_sightings = db.get_by_class("person")
        assert len(person_sightings) == 2
        assert all(s["class_label"] == "person" for s in person_sightings)

    def test_search_filters(self, db):
        db.add_sighting(class_label="person", confidence=0.5, bbox=(0, 0, 10, 10), center=(5, 5))
        db.add_sighting(class_label="car", confidence=0.9, bbox=(0, 0, 10, 10), center=(5, 5))
        db.add_sighting(class_label="person", confidence=0.95, bbox=(0, 0, 10, 10), center=(5, 5))

        # Filter by confidence
        high_conf = db.search(min_confidence=0.9)
        assert len(high_conf) == 2

        # Filter by class + confidence
        person_high = db.search(class_label="person", min_confidence=0.9)
        assert len(person_high) == 1

    def test_update_track(self, db):
        sid = db.add_sighting(
            class_label="drone",
            confidence=0.85,
            bbox=(300, 200, 40, 30),
            center=(320, 215),
            track_id=42,
        )
        db.update_track(42, sid)

        track = db.get_track(42)
        assert track is not None
        assert track["track_id"] == 42
        assert track["class_label"] == "drone"

    def test_get_stats(self, db):
        db.add_sighting(class_label="person", confidence=0.9, bbox=(0, 0, 10, 10), center=(5, 5))
        db.add_sighting(class_label="person", confidence=0.8, bbox=(0, 0, 10, 10), center=(5, 5))
        db.add_sighting(class_label="car", confidence=0.85, bbox=(0, 0, 10, 10), center=(5, 5))
        db.add_sighting(class_label="drone", confidence=0.7, bbox=(0, 0, 10, 10), center=(5, 5),
                        anomaly_score=0.8)

        stats = db.get_stats()
        assert stats["total_sightings"] == 4
        assert stats["by_class"]["person"] == 2
        assert stats["by_class"]["car"] == 1

    def test_export_json(self, db, tmp_path):
        db.add_sighting(class_label="person", confidence=0.9, bbox=(0, 0, 10, 10), center=(5, 5))
        db.add_sighting(class_label="car", confidence=0.8, bbox=(0, 0, 10, 10), center=(5, 5))

        output = str(tmp_path / "export.json")
        db.export_json(output)
        assert os.path.exists(output)
        assert os.path.getsize(output) > 0

    def test_export_csv(self, db, tmp_path):
        db.add_sighting(class_label="person", confidence=0.9, bbox=(0, 0, 10, 10), center=(5, 5))

        output = str(tmp_path / "export.csv")
        db.export_csv(output)
        assert os.path.exists(output)
        assert os.path.getsize(output) > 0

    def test_cleanup_old(self, db):
        import time
        # Add a sighting with old timestamp
        old_time = time.time() - (60 * 86400)  # 60 days ago
        db._conn.execute(
            """INSERT INTO sightings (
                timestamp, datetime_iso, class_label, confidence,
                bbox_x, bbox_y, bbox_w, bbox_h, center_x, center_y,
                velocity_x, velocity_y, speed,
                estimated_distance_m, estimated_size_m,
                anomaly_score, anomaly_flags, track_id,
                camera_index, gps_lat, gps_lon, snapshot_path,
                trajectory, metadata, created_at
            ) VALUES (?, ?, ?, ?, 0, 0, 10, 10, 5, 5, 0, 0, 0, NULL, NULL, 0, '[]', NULL, 0, NULL, NULL, NULL, '[]', '{}', ?)""",
            (old_time, "2024-01-01", "person", 0.9, old_time),
        )
        db._conn.commit()

        # Verify it exists
        assert db.get_recent(limit=100)[0]["class_label"] == "person"

        # Cleanup (default 30 day retention)
        db.cleanup_old()

        # Should be gone
        recent = db.get_recent(limit=100)
        assert len(recent) == 0
