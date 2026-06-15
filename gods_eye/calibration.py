"""
calibration.py — Gods-Eye Camera Calibration

Calibrates camera FOV for accurate distance estimation.
Saves per-camera profiles for persistent accuracy.
"""

import json
import time
from pathlib import Path
from typing import Optional

from gods_eye.config import Config


class CameraProfile:
    """Per-camera calibration data."""

    def __init__(
        self,
        camera_index: int = 0,
        horizontal_fov: float = 60.0,
        vertical_fov: float = 40.0,
        frame_width: int = 640,
        frame_height: int = 480,
        focal_length_mm: Optional[float] = None,
        sensor_width_mm: Optional[float] = None,
        calibrated_at: float = 0.0,
    ):
        self.camera_index = camera_index
        self.horizontal_fov = horizontal_fov
        self.vertical_fov = vertical_fov
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.focal_length_mm = focal_length_mm
        self.sensor_width_mm = sensor_width_mm
        self.calibrated_at = calibrated_at or time.time()

    def to_dict(self) -> dict:
        return {
            "camera_index": self.camera_index,
            "horizontal_fov": self.horizontal_fov,
            "vertical_fov": self.vertical_fov,
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "focal_length_mm": self.focal_length_mm,
            "sensor_width_mm": self.sensor_width_mm,
            "calibrated_at": self.calibrated_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CameraProfile":
        return cls(**data)

    @property
    def label(self) -> str:
        return f"Camera {self.camera_index} ({self.frame_width}x{self.frame_height})"


class CalibrationManager:
    """Manages camera calibration profiles."""

    def __init__(self, profile_dir: str = None):
        self.profile_dir = Path(profile_dir) if profile_dir else Config.DATA_DIR / "calibration"
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        self.profiles: dict[int, CameraProfile] = {}
        self._load_all()

    def _profile_path(self, camera_index: int) -> Path:
        return self.profile_dir / f"camera_{camera_index}.json"

    def _load_all(self):
        """Load all saved calibration profiles."""
        for p in self.profile_dir.glob("camera_*.json"):
            try:
                with open(p) as f:
                    data = json.load(f)
                profile = CameraProfile.from_dict(data)
                self.profiles[profile.camera_index] = profile
            except Exception:
                pass

    def get_profile(self, camera_index: int) -> Optional[CameraProfile]:
        """Get calibration profile for a camera."""
        return self.profiles.get(camera_index)

    def save_profile(self, profile: CameraProfile):
        """Save a calibration profile."""
        self.profiles[profile.camera_index] = profile
        path = self._profile_path(profile.camera_index)
        with open(path, "w") as f:
            json.dump(profile.to_dict(), f, indent=2)

    def delete_profile(self, camera_index: int) -> bool:
        """Delete a calibration profile."""
        path = self._profile_path(camera_index)
        if path.exists():
            path.unlink()
            self.profiles.pop(camera_index, None)
            return True
        return False

    # ── Calibration Methods ──────────────────────────────────────────

    @staticmethod
    def calibrate_from_known_object(
        object_width_meters: float,
        object_distance_meters: float,
        apparent_width_pixels: int,
        frame_width: int,
    ) -> float:
        """
        Calculate horizontal FOV from a known object.

        Args:
            object_width_meters: Real width of the object in meters
            object_distance_meters: Distance to the object in meters
            apparent_width_pixels: How wide the object appears in pixels
            frame_width: Total frame width in pixels

        Returns:
            Horizontal FOV in degrees
        """
        if apparent_width_pixels <= 0 or object_distance_meters <= 0:
            return 60.0  # default

        # Angular width of object
        angular_width_rad = 2 * math.atan(
            object_width_meters / (2 * object_distance_meters)
        )

        # FOV = angular_width * (frame_width / apparent_width)
        fov_rad = angular_width_rad * (frame_width / apparent_width_pixels)
        fov_deg = math.degrees(fov_rad)

        return max(10.0, min(180.0, fov_deg))

    @staticmethod
    def calibrate_from_focal_length(
        focal_length_mm: float,
        sensor_width_mm: float,
    ) -> float:
        """
        Calculate horizontal FOV from camera specs.

        Args:
            focal_length_mm: Lens focal length in mm
            sensor_width_mm: Sensor width in mm

        Returns:
            Horizontal FOV in degrees
        """
        if focal_length_mm <= 0 or sensor_width_mm <= 0:
            return 60.0

        fov_rad = 2 * math.atan(sensor_width_mm / (2 * focal_length_mm))
        return math.degrees(fov_rad)

    @staticmethod
    def calibrate_from_pan(
        total_pan_degrees: float,
        frames_panned: int,
        frame_width: int,
    ) -> float:
        """
        Calculate FOV from a panning calibration.
        User pans camera by known angle and we count frames.

        Args:
            total_pan_degrees: Total degrees panned
            frames_panned: Number of frames it took
            frame_width: Frame width in pixels

        Returns:
            Per-frame FOV estimate (simplified)
        """
        if frames_panned <= 0:
            return 60.0
        return total_pan_degrees / frames_panned

    def create_default_profile(self, camera_index: int) -> CameraProfile:
        """Create a default calibration profile."""
        profile = CameraProfile(
            camera_index=camera_index,
            horizontal_fov=Config.CAMERA_FOV_DEGREES,
            vertical_fov=Config.CAMERA_FOV_DEGREES * 0.67,  # 4:3 aspect
            calibrated_at=time.time(),
        )
        self.save_profile(profile)
        return profile

    def get_fov_for_camera(self, camera_index: int) -> float:
        """Get horizontal FOV for a camera, loading calibration if available."""
        profile = self.get_profile(camera_index)
        if profile:
            return profile.horizontal_fov
        return Config.CAMERA_FOV_DEGREES


# Need math for calibration methods
import math
