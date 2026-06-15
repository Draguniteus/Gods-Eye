"""
database.py — Gods-Eye Sighting Database (SQLite)

Manages persistent sighting logs with snapshots, trajectories, anomaly flags,
and export capabilities. Lightweight, no server required.
"""

import json
import os
import sqlite3
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from gods_eye.config import Config


class SightingDB:
    """SQLite-backed sighting database."""

    def __init__(self, db_path: Optional[str] = None):
        if db_path is None:
            db_path = str(Config.DATA_DIR / "sightings.db")
        self.db_path = db_path
        self._conn = None
        self._connect()
        self._init_schema()

    def _connect(self):
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=5000")

    def _init_schema(self):
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS sightings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                datetime_iso TEXT NOT NULL,
                class_label TEXT NOT NULL,
                confidence REAL NOT NULL,
                bbox_x INTEGER NOT NULL,
                bbox_y INTEGER NOT NULL,
                bbox_w INTEGER NOT NULL,
                bbox_h INTEGER NOT NULL,
                center_x REAL NOT NULL,
                center_y REAL NOT NULL,
                velocity_x REAL DEFAULT 0,
                velocity_y REAL DEFAULT 0,
                speed REAL DEFAULT 0,
                estimated_distance_m REAL,
                estimated_size_m REAL,
                anomaly_score REAL DEFAULT 0,
                anomaly_flags TEXT DEFAULT '[]',
                track_id INTEGER,
                camera_index INTEGER DEFAULT 0,
                gps_lat REAL,
                gps_lon REAL,
                snapshot_path TEXT,
                trajectory TEXT,
                metadata TEXT DEFAULT '{}',
                created_at REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_sightings_class ON sightings(class_label);
            CREATE INDEX IF NOT EXISTS idx_sightings_time ON sightings(timestamp);
            CREATE INDEX IF NOT EXISTS idx_sightings_anomaly ON sightings(anomaly_score);
            CREATE INDEX IF NOT EXISTS idx_sightings_track ON sightings(track_id);

            CREATE TABLE IF NOT EXISTS tracks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                track_id INTEGER NOT NULL UNIQUE,
                first_seen REAL NOT NULL,
                last_seen REAL NOT NULL,
                class_label TEXT NOT NULL,
                max_confidence REAL NOT NULL,
                frame_count INTEGER DEFAULT 0,
                total_duration REAL DEFAULT 0,
                avg_speed REAL DEFAULT 0,
                max_anomaly_score REAL DEFAULT 0,
                camera_index INTEGER DEFAULT 0,
                gps_lat REAL,
                gps_lon REAL,
                trajectory_summary TEXT,
                created_at REAL NOT NULL
            );
        """)
        self._conn.commit()

    # ── Sighting Operations ──────────────────────────────────────────

    def add_sighting(
        self,
        class_label: str,
        confidence: float,
        bbox: tuple,  # (x, y, w, h)
        center: tuple,  # (cx, cy)
        track_id: Optional[int] = None,
        velocity: tuple = (0.0, 0.0),
        speed: float = 0.0,
        estimated_distance: Optional[float] = None,
        estimated_size: Optional[float] = None,
        anomaly_score: float = 0.0,
        anomaly_flags: Optional[list] = None,
        camera_index: int = 0,
        gps_lat: Optional[float] = None,
        gps_lon: Optional[float] = None,
        snapshot_path: Optional[str] = None,
        trajectory: Optional[list] = None,
        metadata: Optional[dict] = None,
    ) -> int:
        """Insert a new sighting record. Returns row ID."""
        now = time.time()
        dt_iso = datetime.fromtimestamp(now).isoformat()

        self._conn.execute(
            """INSERT INTO sightings (
                timestamp, datetime_iso, class_label, confidence,
                bbox_x, bbox_y, bbox_w, bbox_h, center_x, center_y,
                velocity_x, velocity_y, speed,
                estimated_distance_m, estimated_size_m,
                anomaly_score, anomaly_flags, track_id,
                camera_index, gps_lat, gps_lon, snapshot_path,
                trajectory, metadata, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                now, dt_iso, class_label, confidence,
                bbox[0], bbox[1], bbox[2], bbox[3], center[0], center[1],
                velocity[0], velocity[1], speed,
                estimated_distance, estimated_size,
                anomaly_score, json.dumps(anomaly_flags or []), track_id,
                camera_index, gps_lat, gps_lon, snapshot_path,
                json.dumps(trajectory or []), json.dumps(metadata or {}),
                now,
            ),
        )
        self._conn.commit()
        return self._conn.execute("SELECT last_insert_rowid()").fetchone()[0]

    def update_track(self, track_id: int, sighting_id: int):
        """Update or create a track summary record."""
        now = time.time()
        existing = self._conn.execute(
            "SELECT * FROM tracks WHERE track_id = ?", (track_id,)
        ).fetchone()

        if existing:
            self._conn.execute(
                """UPDATE tracks SET
                    last_seen = ?, frame_count = frame_count + 1,
                    total_duration = ? - first_seen,
                    created_at = ?
                WHERE track_id = ?""",
                (now, now, now, track_id),
            )
        else:
            # Pull latest sighting data for track creation
            s = self._conn.execute(
                "SELECT * FROM sightings WHERE id = ?", (sighting_id,)
            ).fetchone()
            if s:
                self._conn.execute(
                    """INSERT INTO tracks (
                        track_id, first_seen, last_seen, class_label,
                        max_confidence, frame_count, total_duration,
                        avg_speed, max_anomaly_score, camera_index,
                        gps_lat, gps_lon, created_at
                    ) VALUES (?, ?, ?, ?, ?, 1, 0, ?, ?, ?, ?, ?, ?)""",
                    (
                        track_id, now, now, s["class_label"],
                        s["confidence"], s["speed"], s["anomaly_score"],
                        s["camera_index"], s["gps_lat"], s["gps_lon"], now,
                    ),
                )
        self._conn.commit()

    # ── Queries ──────────────────────────────────────────────────────

    def get_recent(self, limit: int = 100, offset: int = 0) -> list:
        """Get recent sightings, newest first."""
        rows = self._conn.execute(
            "SELECT * FROM sightings ORDER BY timestamp DESC LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_by_class(self, class_label: str, limit: int = 50) -> list:
        """Get sightings for a specific class."""
        rows = self._conn.execute(
            "SELECT * FROM sightings WHERE class_label = ? ORDER BY timestamp DESC LIMIT ?",
            (class_label, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_anomalous(self, min_score: float = None, limit: int = 50) -> list:
        """Get sightings flagged as anomalous."""
        threshold = min_score or Config.ANOMALY_SCORE_THRESHOLD
        rows = self._conn.execute(
            "SELECT * FROM sightings WHERE anomaly_score >= ? ORDER BY anomaly_score DESC LIMIT ?",
            (threshold, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_track(self, track_id: int) -> Optional[dict]:
        """Get track summary."""
        row = self._conn.execute(
            "SELECT * FROM tracks WHERE track_id = ?", (track_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_track_sightings(self, track_id: int, limit: int = 500) -> list:
        """Get all sightings for a track."""
        rows = self._conn.execute(
            "SELECT * FROM sightings WHERE track_id = ? ORDER BY timestamp ASC LIMIT ?",
            (track_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_stats(self) -> dict:
        """Get summary statistics."""
        total = self._conn.execute("SELECT COUNT(*) as c FROM sightings").fetchone()["c"]
        classes = self._conn.execute(
            "SELECT class_label, COUNT(*) as cnt FROM sightings GROUP BY class_label ORDER BY cnt DESC"
        ).fetchall()
        anomalous = self._conn.execute(
            f"SELECT COUNT(*) as c FROM sightings WHERE anomaly_score >= {Config.ANOMALY_SCORE_THRESHOLD}"
        ).fetchone()["c"]
        tracks = self._conn.execute("SELECT COUNT(*) as c FROM tracks").fetchone()["c"]

        return {
            "total_sightings": total,
            "unique_tracks": tracks,
            "anomalous_count": anomalous,
            "by_class": {r["class_label"]: r["cnt"] for r in classes},
        }

    def search(
        self,
        class_label: Optional[str] = None,
        min_confidence: Optional[float] = None,
        min_anomaly: Optional[float] = None,
        since: Optional[float] = None,
        until: Optional[float] = None,
        limit: int = 200,
    ) -> list:
        """Flexible search with filters."""
        conditions = []
        params = []

        if class_label:
            conditions.append("class_label = ?")
            params.append(class_label)
        if min_confidence is not None:
            conditions.append("confidence >= ?")
            params.append(min_confidence)
        if min_anomaly is not None:
            conditions.append("anomaly_score >= ?")
            params.append(min_anomaly)
        if since is not None:
            conditions.append("timestamp >= ?")
            params.append(since)
        if until is not None:
            conditions.append("timestamp <= ?")
            params.append(until)

        where = " AND ".join(conditions) if conditions else "1"
        query = f"SELECT * FROM sightings WHERE {where} ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        rows = self._conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    # ── Maintenance ──────────────────────────────────────────────────

    def cleanup_old(self, days: int = None):
        """Delete sightings and snapshots older than retention period."""
        retention = days or Config.DB_RETENTION_DAYS
        cutoff = time.time() - (retention * 86400)

        # Get snapshot paths to delete
        old = self._conn.execute(
            "SELECT snapshot_path FROM sightings WHERE timestamp < ? AND snapshot_path IS NOT NULL",
            (cutoff,),
        ).fetchall()

        for row in old:
            if row["snapshot_path"]:
                try:
                    os.remove(row["snapshot_path"])
                except OSError:
                    pass

        self._conn.execute("DELETE FROM sightings WHERE timestamp < ?", (cutoff,))
        self._conn.execute("DELETE FROM tracks WHERE last_seen < ?", (cutoff,))
        self._conn.commit()

    def cleanup_snapshots(self, max_mb: int = None):
        """Remove oldest snapshots if total size exceeds limit."""
        max_bytes = (max_mb or Config.DB_MAX_SNAPSHOTS_MB) * 1024 * 1024

        # Calculate total snapshot size
        total = 0
        rows = self._conn.execute(
            "SELECT id, snapshot_path FROM sightings WHERE snapshot_path IS NOT NULL ORDER BY timestamp ASC"
        ).fetchall()

        to_delete = []
        for row in rows:
            try:
                size = os.path.getsize(row["snapshot_path"])
                total += size
                if total > max_bytes:
                    to_delete.append(row["id"])
            except OSError:
                to_delete.append(row["id"])

        if to_delete:
            placeholders = ",".join("?" * len(to_delete))
            self._conn.execute(
                f"UPDATE sightings SET snapshot_path = NULL WHERE id IN ({placeholders})",
                to_delete,
            )
            self._conn.commit()

    def close(self):
        if self._conn:
            self._conn.close()
            self._conn = None

    # ── Snapshot Helper ──────────────────────────────────────────────

    def save_snapshot(self, frame: np.ndarray, sighting_id: int) -> Optional[str]:
        """Save a frame snapshot and link it to a sighting."""
        filename = f"sighting_{sighting_id}_{int(time.time())}.{Config.DB_SNAPSHOT_FORMAT}"
        path = Config.SNAPSHOT_DIR / filename

        try:
            if Config.DB_SNAPSHOT_FORMAT == "jpg":
                cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, Config.DB_SNAPSHOT_QUALITY])
            else:
                cv2.imwrite(str(path), frame)
            return str(path)
        except Exception:
            return None

    # ── Export ───────────────────────────────────────────────────────

    def export_json(self, output_path: str, filters: dict = None) -> str:
        """Export sightings to JSON file."""
        filters = filters or {}
        sightings = self.search(**filters)
        # Parse JSON strings back to objects
        for s in sightings:
            try:
                s["anomaly_flags"] = json.loads(s["anomaly_flags"])
                s["trajectory"] = json.loads(s["trajectory"])
                s["metadata"] = json.loads(s["metadata"])
            except (json.JSONDecodeError, TypeError):
                pass

        export_data = {
            "exported_at": datetime.now().isoformat(),
            "total": len(sightings),
            "sightings": sightings,
        }

        with open(output_path, "w") as f:
            json.dump(export_data, f, indent=2)
        return output_path

    def export_csv(self, output_path: str, filters: dict = None) -> str:
        """Export sightings to CSV file."""
        import csv
        filters = filters or {}
        sightings = self.search(**filters)

        if not sightings:
            return ""

        fieldnames = [
            "id", "timestamp", "datetime_iso", "class_label", "confidence",
            "bbox_x", "bbox_y", "bbox_w", "bbox_h", "center_x", "center_y",
            "velocity_x", "velocity_y", "speed", "estimated_distance_m",
            "estimated_size_m", "anomaly_score", "anomaly_flags", "track_id",
            "camera_index", "gps_lat", "gps_lon", "snapshot_path",
        ]

        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for s in sightings:
                writer.writerow({k: s.get(k) for k in fieldnames})

        return output_path
