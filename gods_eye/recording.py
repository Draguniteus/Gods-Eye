"""
recording.py — Gods-Eye Recording and Snapshot Engine

Handles video recording and snapshot capture with configurable codecs and limits.
"""

import os
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from gods_eye.config import Config


class Recorder:
    """Video recording with auto-stop and size limits."""

    def __init__(self):
        self.writer = None
        self.recording = False
        self.start_time = None
        self.recording_path = None
        self.frame_count = 0

    def start(self, frame_width: int, frame_height: int,
              fps: int = None, output_dir: str = None) -> Optional[str]:
        """Start recording. Returns file path or None on failure."""
        if self.recording:
            self.stop()

        fps = fps or Config.RECORD_FPS
        out_dir = Path(output_dir) if output_dir else Config.DATA_DIR / "recordings"
        out_dir.mkdir(parents=True, exist_ok=True)

        timestamp = int(time.time())
        filename = f"gods_eye_{timestamp}.{Config.RECORD_FORMAT}"
        path = str(out_dir / filename)

        try:
            fourcc = cv2.VideoWriter.fourcc(*Config.RECORD_CODEC)
            self.writer = cv2.VideoWriter(
                path, fourcc, fps, (frame_width, frame_height),
            )
            if not self.writer.isOpened():
                return None

            self.recording = True
            self.start_time = time.time()
            self.recording_path = path
            self.frame_count = 0
            return path
        except Exception:
            return None

    def write_frame(self, frame: np.ndarray):
        """Write a frame to the recording."""
        if not self.recording or self.writer is None:
            return

        # Check max duration
        elapsed = time.time() - self.start_time
        max_seconds = Config.RECORD_MAX_MINUTES * 60
        if elapsed > max_seconds:
            self.stop()
            return

        self.writer.write(frame)
        self.frame_count += 1

    def stop(self) -> Optional[str]:
        """Stop recording. Returns file path."""
        path = self.recording_path
        if self.writer:
            try:
                self.writer.release()
            except Exception:
                pass
            self.writer = None
        self.recording = False
        self.start_time = None
        return path

    @property
    def duration(self) -> float:
        if not self.recording or not self.start_time:
            return 0.0
        return time.time() - self.start_time

    @property
    def elapsed_str(self) -> str:
        secs = self.duration
        mins = int(secs // 60)
        secs = int(secs % 60)
        return f"{mins:02d}:{secs:02d}"


class SnapshotManager:
    """Manages snapshot capture with automatic cleanup."""

    def capture(
        self,
        frame: np.ndarray,
        filename: str = None,
        quality: int = None,
    ) -> Optional[str]:
        """Save a single frame snapshot."""
        if filename is None:
            timestamp = int(time.time())
            filename = f"snapshot_{timestamp}.{Config.DB_SNAPSHOT_FORMAT}"

        path = Config.SNAPSHOT_DIR / filename
        quality = quality or Config.DB_SNAPSHOT_QUALITY

        try:
            if Config.DB_SNAPSHOT_FORMAT == "jpg":
                cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
            else:
                cv2.imwrite(str(path), frame)
            return str(path)
        except Exception:
            return None

    def capture_cropped(
        self,
        frame: np.ndarray,
        bbox: tuple,  # (x, y, w, h)
        pad: int = 20,
        filename: str = None,
    ) -> Optional[str]:
        """Save a cropped snapshot around a bounding box."""
        h, w = frame.shape[:2]
        x1, y1, bw, bh = bbox

        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(w, x1 + bw + pad * 2)
        y2 = min(h, y1 + bh + pad * 2)

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        return self.capture(crop, filename)

    def cleanup_old(self, max_mb: int = None) -> int:
        """Remove snapshots exceeding size limit. Returns count deleted."""
        max_bytes = (max_mb or Config.DB_MAX_SNAPSHOTS_MB) * 1024 * 1024
        deleted = 0

        try:
            files = sorted(
                Config.SNAPSHOT_DIR.glob("*.jpg")
            )
            total = sum(f.stat().st_size for f in files if f.is_file())

            for f in files:
                if total <= max_bytes:
                    break
                try:
                    size = f.stat().st_size
                    f.unlink()
                    total -= size
                    deleted += 1
                except OSError:
                    pass
        except Exception:
            pass

        return deleted
