"""
distance.py — Gods-Eye Size and Distance Estimation

Estimates real-world distance and size of detected objects using:
- Apparent bounding box dimensions
- Camera field of view
- Assumed real-world object sizes
- Angular velocity for speed estimation
"""

import math
from typing import Optional

from gods_eye.config import Config


class DistanceEstimator:
    """Estimates distance, size, and speed from bounding box observations."""

    def __init__(self, camera_fov_degrees: float = None):
        self.camera_fov = camera_fov_degrees or Config.CAMERA_FOV_DEGREES
        self._smoothed_distances: dict[int, float] = {}

    def estimate_distance(
        self,
        class_label: str,
        bbox: tuple,  # (x, y, w, h)
        frame_width: int,
        confidence: float = 1.0,
        track_id: Optional[int] = None,
    ) -> Optional[float]:
        """
        Estimate distance to object in meters.
        Returns None if estimation isn't possible.
        """
        if confidence < Config.DISTANCE_MIN_CONFIDENCE:
            return None

        assumed_size = Config.OBJECT_SIZES_METERS.get(class_label)
        if assumed_size is None:
            return None

        _, _, box_w, box_h = bbox
        apparent_size = max(box_w, box_h)

        if apparent_size <= 0 or frame_width <= 0:
            return None

        # Angular size of object (degrees)
        angular_size = (apparent_size / frame_width) * self.camera_fov

        # Distance using small angle approximation
        # distance = real_size / (2 * tan(angular_size / 2))
        angular_rad = math.radians(angular_size / 2)
        if angular_rad <= 0:
            return None

        distance = assumed_size / (2 * math.tan(angular_rad))

        # Apply exponential smoothing for stability
        if track_id is not None and track_id in self._smoothed_distances:
            prev = self._smoothed_distances[track_id]
            alpha = Config.DISTANCE_SMOOTHING
            distance = alpha * prev + (1 - alpha) * distance

        if track_id is not None:
            self._smoothed_distances[track_id] = distance

        return max(0.5, distance)  # minimum 0.5m

    def estimate_speed(
        self,
        track: "Track",
        frame_fps: float,
        distance: Optional[float],
    ) -> Optional[float]:
        """
        Estimate real-world speed in m/s.
        Requires distance estimate and track velocity.
        """
        if distance is None or track is None:
            return None

        # Convert pixel velocity to angular velocity (degrees/s)
        pixel_speed = track.speed
        angular_speed = (pixel_speed / 640) * self.camera_fov * frame_fps  # degrees/s

        # Convert to m/s using distance
        # v = distance * angular_speed_in_radians
        angular_rad = math.radians(angular_speed)
        speed = distance * angular_rad

        return max(0.0, speed)

    def estimate_size(
        self,
        distance: Optional[float],
        bbox: tuple,
        frame_width: int,
    ) -> Optional[float]:
        """
        Estimate real-world size in meters from bounding box and distance.
        """
        if distance is None:
            return None

        _, _, box_w, box_h = bbox
        apparent_size = max(box_w, box_h)

        angular_size = (apparent_size / frame_width) * self.camera_fov
        angular_rad = math.radians(angular_size)

        # size = 2 * distance * tan(angular_size / 2)
        size = 2 * distance * math.tan(angular_rad / 2)

        return max(0.01, size)

    def classify_distance_range(self, distance: Optional[float]) -> str:
        """Human-readable distance classification."""
        if distance is None:
            return "N/A"
        if distance < 5:
            return "VERY CLOSE"
        if distance < 20:
            return "CLOSE"
        if distance < 100:
            return "MEDIUM"
        if distance < 500:
            return "FAR"
        if distance < 2000:
            return "VERY FAR"
        return "EXTREME"

    def classify_speed_range(self, speed: Optional[float]) -> str:
        """Human-readable speed classification."""
        if speed is None:
            return "N/A"
        if speed < 1:
            return "STATIONARY"
        if speed < 5:
            return "SLOW"
        if speed < 20:
            return "MODERATE"
        if speed < 60:
            return "FAST"
        if speed < 200:
            return "VERY FAST"
        return "EXTREME"

    def clear(self):
        """Clear smoothed distance cache."""
        self._smoothed_distances.clear()

    def clear_track(self, track_id: int):
        """Clear distance cache for a specific track."""
        self._smoothed_distances.pop(track_id, None)
