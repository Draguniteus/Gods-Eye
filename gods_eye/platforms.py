"""
platforms.py — Gods-Eye Platform Detection and Routing

Detects Android vs Desktop and configures paths, model sizes, and defaults.
"""

import os
import sys
from pathlib import Path

from gods_eye.config import Config


def detect_platform():
    """Detect if running on Android or desktop."""
    is_android = (
        sys.platform.startswith("android")
        or "android" in os.environ.get("PATH", "").lower()
        or "ANDROID_ROOT" in os.environ
        or "ANDROID_DATA" in os.environ
    )
    Config.IS_ANDROID = is_android
    return is_android


def setup_paths():
    """Configure platform-specific paths and defaults."""
    is_android = detect_platform()

    if is_android:
        Config.MODEL_DIR = Path("/storage/emulated/0/Python Projects/models")
        Config.DATA_DIR = Path("/storage/emulated/0/Python Projects/gods_eye_data")
        Config.SNAPSHOT_DIR = Config.DATA_DIR / "snapshots"
        Config.YOLO_MODEL_SIZE = "n"  # nano for mobile
        Config.CAMERA_INDICES = [0]
    else:
        home = Path.home()
        Config.MODEL_DIR = home / "GodsEye" / "models"
        Config.DATA_DIR = home / "GodsEye" / "data"
        Config.SNAPSHOT_DIR = Config.DATA_DIR / "snapshots"
        # Desktop can use larger models
        Config.YOLO_MODEL_SIZE = "s"  # small for desktop
        # Detect available cameras
        Config.CAMERA_INDICES = _detect_cameras()

    # Ensure directories exist
    Config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    Config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    Config.SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)

    return is_android


def _detect_cameras(max_index=8):
    """Scan for available camera indices (desktop only)."""
    import cv2
    available = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            available.append(i)
            cap.release()
    return available if available else [0]


def get_model_paths():
    """Return dict of expected model paths for the current platform."""
    model_dir = Config.MODEL_DIR
    size = Config.YOLO_MODEL_SIZE

    paths = {
        "yolo_onnx": model_dir / f"yolov8{size}.onnx",
        "yolo_pt": model_dir / f"yolov8{size}.pt",
        # Fallback to nano if selected model not found
        "yolo_onnx_fallback": model_dir / "yolov8n.onnx",
    }
    return paths


def platform_label():
    """Human-readable platform label for UI."""
    if Config.IS_ANDROID:
        return "ANDROID"
    else:
        return f"DESKTOP ({sys.platform})"
