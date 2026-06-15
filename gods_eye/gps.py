"""
gps.py — Gods-Eye GPS Location Service

Provides GPS coordinates for sighting logging.
- Android: uses android.location API
- Desktop: uses manual coordinates, GPS dongle, or IP geolocation
"""

import math
import time
from typing import Optional


class GPSService:
    """GPS coordinate provider with platform detection."""

    def __init__(self):
        self.latitude: Optional[float] = None
        self.longitude: Optional[float] = None
        self.altitude: Optional[float] = None
        self.accuracy: Optional[float] = None
        self.last_update: float = 0.0
        self.available = False
        self._provider = "none"
        self._manual_lat = 0.0
        self._manual_lon = 0.0
        self._try_android_gps()

    def _try_android_gps(self):
        """Try to initialize Android GPS."""
        try:
            from android import mActivity
            from jnius import autoclass

            LocationManager = autoclass('android.location.LocationManager')
            Context = autoclass('android.content.Context')

            self._location_manager = mActivity.getSystemService(Context.LOCATION_SERVICE)
            self._provider = "android"
            self.available = True
            self._update_location()
        except Exception:
            self._provider = "none"
            self.available = False

    def _update_location(self):
        """Get latest GPS location (Android only)."""
        if self._provider != "android":
            return
        try:
            location = self._location_manager.getLastKnownLocation("gps")
            if location is None:
                location = self._location_manager.getLastKnownLocation("network")
            if location is not None:
                self.latitude = location.getLatitude()
                self.longitude = location.getLongitude()
                self.altitude = location.getAltitude() if location.hasAltitude() else None
                self.accuracy = location.getAccuracy()
                self.last_update = time.time()
        except Exception:
            pass

    def set_manual(self, lat: float, lon: float):
        """Set manual coordinates (desktop or override)."""
        self._manual_lat = lat
        self._manual_lon = lon
        self.latitude = lat
        self.longitude = lon
        self._provider = "manual"
        self.available = True

    def get_coords(self) -> tuple:
        """Get current (lat, lon) tuple. Updates Android GPS if available."""
        if self._provider == "android":
            self._update_location()

        return (self.latitude, self.longitude)

    def get_dict(self) -> dict:
        """Get GPS data as dict for database insertion."""
        lat, lon = self.get_coords()
        return {
            "lat": lat,
            "lon": lon,
            "altitude": self.altitude,
            "accuracy": self.accuracy,
            "provider": self._provider,
            "last_update": self.last_update,
        }

    @staticmethod
    def format_coords(lat: Optional[float], lon: Optional[float]) -> str:
        """Format coordinates as human-readable string."""
        if lat is None or lon is None:
            return "N/A"

        lat_dir = "N" if lat >= 0 else "S"
        lon_dir = "E" if lon >= 0 else "W"
        return f"{abs(lat):.6f}{lat_dir} {abs(lon):.6f}{lon_dir}"

    @staticmethod
    def distance_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Calculate distance between two GPS points in meters (Haversine)."""
        R = 6371000  # Earth radius in meters

        dlat = math.radians(lat2 - lat1)
        dlon = math.radians(lon2 - lon1)

        a = (math.sin(dlat / 2) ** 2 +
             math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) *
             math.sin(dlon / 2) ** 2)
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

        return R * c

    @property
    def status_text(self) -> str:
        """Human-readable GPS status."""
        if not self.available:
            return "GPS: OFF"
        lat, lon = self.get_coords()
        if lat is None:
            return "GPS: NO FIX"
        return f"GPS: {self.format_coords(lat, lon)}"
