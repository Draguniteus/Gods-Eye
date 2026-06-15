"""
Gods-Eye — Advanced Multi-Object Detection and Tracking System

Forked from MINOS - SIGINT UFO Scanner (MIT License, Tyler Vinge 2026).
Rebranded and massively expanded with multi-object tracking, anomaly detection,
distance estimation, sighting database, GPS, alerts, and recording capabilities.
"""

from gods_eye.config import Config
from gods_eye.platforms import detect_platform, setup_paths, platform_label, get_model_paths
from gods_eye.database import SightingDB
from gods_eye.detector import Detector, DetectionResult
from gods_eye.tracker import MultiObjectTracker, Track
from gods_eye.anomaly import AnomalyEngine, AnomalyFlags
from gods_eye.distance import DistanceEstimator
from gods_eye.recording import Recorder, SnapshotManager
from gods_eye.gps import GPSService
from gods_eye.alerts import AlertSystem, AlertConfig
from gods_eye.calibration import CalibrationManager, CameraProfile

__version__ = "3.0.0"
__all__ = [
    "Config",
    "detect_platform", "setup_paths", "platform_label", "get_model_paths",
    "SightingDB",
    "Detector", "DetectionResult",
    "MultiObjectTracker", "Track",
    "AnomalyEngine", "AnomalyFlags",
    "DistanceEstimator",
    "Recorder", "SnapshotManager",
    "GPSService",
    "AlertSystem", "AlertConfig",
    "CalibrationManager", "CameraProfile",
]
