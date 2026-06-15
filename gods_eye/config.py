"""
config.py — Gods-Eye Central Configuration

All tunable parameters live here. Edit these instead of hunting magic numbers.
Platform-specific defaults are set in platforms.py at runtime.
"""

import numpy as np


class Config:
    # ── Platform ──────────────────────────────────────────────────────
    # These get overridden by platforms.py at startup
    IS_ANDROID = False
    MODEL_DIR = None
    DATA_DIR = None
    SNAPSHOT_DIR = None

    # ── Camera ────────────────────────────────────────────────────────
    CAMERA_WIDTH = 640
    CAMERA_HEIGHT = 480
    CAMERA_FPS = 30
    CAMERA_INDEX = 0
    CAMERA_INDICES = [0]  # desktop multi-camera list
    ZOOM_MIN = 1.0
    ZOOM_MAX = 6.0
    ZOOM_DEFAULT = 1.0
    CAMERA_FOV_DEGREES = 60.0  # horizontal FOV for distance estimation

    # ── Detection Models ──────────────────────────────────────────────
    YOLO_MODEL_SIZE = "n"          # n/s/m/l — auto-selected by platform
    YOLO_INPUT_SIZE = 640
    YOLO_CONF_THRESHOLD = 0.22
    YOLO_NMS_THRESHOLD = 0.45
    YOLO_CROP_PAD = 128
    YOLO_CROP_MIN_SIZE = 96
    YOLO_INSIDE_BONUS = 0.35
    YOLO_DISTANCE_PENALTY = 0.001
    YOLO_MAX_DETECTIONS = 50       # max objects per frame

    # ── Detection Classes ─────────────────────────────────────────────
    # Extended classes beyond COCO for sky/security surveillance
    NUM_CLASSES = 28  # Total classes in Gods-Eye taxonomy
    DETECTION_CLASSES = [
        # COCO classes (relevant subset)
        "person", "bicycle", "car", "motorcycle", "airplane", "bus",
        "train", "truck", "boat", "bird", "dog", "horse", "sheep",
        "cow", "cat", "backpack", "umbrella", "handbag",
        # Sky/surveillance-specific classes (requires custom model)
        "drone", "helicopter", "balloon", "kite", "blimp",
        "parachute", "rocket", "satellite", "ufo",
        # Generic
        "unknown",
    ]

    # Assumed real-world sizes (meters) for distance estimation
    # Maps class name → typical size (largest dimension)
    OBJECT_SIZES_METERS = {
        "person": 1.7,       # height
        "bicycle": 1.7,      # length
        "car": 4.5,          # length
        "motorcycle": 2.0,
        "airplane": 12.0,    # wingspan (small)
        "bus": 12.0,
        "train": 20.0,
        "truck": 8.0,
        "boat": 5.0,
        "bird": 0.4,         # wingspan
        "dog": 0.8,
        "horse": 2.0,
        "sheep": 1.0,
        "cow": 2.0,
        "cat": 0.5,
        "drone": 0.5,        # diagonal
        "helicopter": 10.0,  # rotor diameter
        "balloon": 3.0,      # diameter (small weather balloon)
        "kite": 1.0,
        "blimp": 20.0,
        "parachute": 8.0,
        "rocket": 30.0,
        "satellite": 5.0,
        "ufo": 5.0,          # default unknown flying object
        "unknown": 1.0,
    }

    # Classes considered "aerial" for anomaly detection
    AERIAL_CLASSES = {"airplane", "bird", "drone", "helicopter", "balloon",
                      "kite", "blimp", "parachute", "rocket", "satellite", "ufo"}

    # Classes considered "security-relevant"
    SECURITY_CLASSES = {"person", "car", "truck", "motorcycle", "drone", "ufo"}

    # ── Micro Motion ─────────────────────────────────────────────────
    MOTION_MIN_AREA = 1
    MOTION_THRESHOLD = 6
    MOTION_BLUR = 1
    MOTION_MAX_POINTS = 220
    MOTION_DECAY_SECONDS = 1.20
    MOTION_HISTORY_MAXLEN = 900
    MOTION_SCANLINE_INTERVAL = 8

    # ── Multi-Object Tracking (ByteTrack-style) ──────────────────────
    TRACK_MAX_AGE = 30             # frames before losing unmatched track
    TRACK_MIN_HITS = 3             # frames to confirm a new track
    TRACK_IOU_THRESHOLD = 0.3     # IoU threshold for matching
    TRACK_LOW_IOU_THRESHOLD = 0.1 # lower threshold for association
    TRACK_MAX_LOST = 15            # frames to keep a lost track
    TRACK_CONF_HIGH = 0.5         # high-confidence detection threshold
    TRACK_CONF_LOW = 0.1          # low-confidence detection threshold

    # ── Advanced Lock (single-target focus mode) ─────────────────────
    LOCK_LOST_SECONDS = 2.2
    LOCK_SEARCH_RADIUS = 72
    CAPTURE_RADIUS = 92
    LOCK_CONFIDENCE_HIGH = 0.35
    LOCK_CONFIDENCE_LOST = 0.20
    CAPTURE_SCORE_DISTANCE_WEIGHT = 2.0
    CAPTURE_SCORE_AREA_BONUS_CAP = 80
    MOTION_REACQUIRE_SCORE_WEIGHT = 2.3
    MOTION_REACQUIRE_AREA_BONUS_CAP = 60
    FLOW_MOTION_BLEND_WEIGHT = 0.55
    TRACK_CONFIDENCE_SMOOTH_UP = 0.28
    TRACK_CONFIDENCE_SMOOTH_DOWN = 0.82
    TRACK_CONFIDENCE_DECAY_RATE = 0.025
    TRACK_CONFIDENCE_DECAY_MULT = 0.92

    # ── Kalman Filter ────────────────────────────────────────────────
    KALMAN_PROCESS_NOISE = 0.018
    KALMAN_MEASUREMENT_NOISE = 0.55
    KALMAN_ERROR_COV_POST = 1.0
    KALMAN_PREDICTION_FRAMES = 5

    # ── Optical Flow ─────────────────────────────────────────────────
    FLOW_RADIUS = 28
    FLOW_MAX_CORNERS = 24
    FLOW_QUALITY_LEVEL = 0.01
    FLOW_MIN_DISTANCE = 3
    FLOW_BLOCK_SIZE = 3
    FLOW_WINDOW_SIZE = 21
    FLOW_MAX_LEVEL = 2
    FLOW_TERM_EPS = 0.03
    FLOW_TERM_MAX_ITER = 12
    FLOW_MIN_GOOD_POINTS = 5

    # ── Anomaly Detection ────────────────────────────────────────────
    ANOMALY_HOVER_SECONDS = 3.0     # hover duration threshold
    ANOMALY_HOVER_VELOCITY = 0.5    # max velocity (px/frame) to count as hover
    ANOMALY_ERRATIC_ANGLE = 60.0    # direction change degrees threshold
    ANOMALY_ERRATIC_WINDOW = 5      # frames to look back
    ANOMALY_MAX_ACCEL = 50.0        # max pixels/frame^2 (physics bound)
    ANOMALY_LOITER_RADIUS = 30      # max radius for loitering detection
    ANOMALY_LOITER_TURNS = 2        # full circles to flag loitering
    ANOMALY_FAST_APPROACH = 20.0    # px/frame closing velocity
    ANOMALY_STATIONARY_SECONDS = 10.0  # unmoving object threshold
    ANOMALY_SCORE_THRESHOLD = 0.6   # flag score above this

    # ── Distance Estimation ──────────────────────────────────────────
    DISTANCE_MIN_CONFIDENCE = 0.3   # only estimate for confident detections
    DISTANCE_SMOOTHING = 0.7        # exponential smoothing factor

    # ── Inspector / Radar ────────────────────────────────────────────
    INSPECTOR_CROP_HALF = 16
    INSPECTOR_PANEL_WIDTH = 200
    INSPECTOR_PANEL_HEIGHT = 174
    INSPECTOR_MARGIN_TOP = 82
    INSPECTOR_MARGIN_RIGHT = 14
    INSPECTOR_MARGIN_BOTTOM = 90
    INSPECTOR_VIEW_PADDING = 9
    INSPECTOR_RETICLE_SIZE = 9
    INSPECTOR_RETICLE_LINE = 15

    RADAR_DECAY_SECONDS = 2.4
    RADAR_RADIUS = 58
    RADAR_MARGIN = 16
    RADAR_SWEEP_SPEED = 4.0
    RADAR_BLIP_MAXLEN = 450
    RADAR_OVERLAY_OPACITY = 0.28
    RADAR_SCALE_FACTOR = 0.92
    RADAR_AREA_SMALL_THRESHOLD = 8

    # ── HUD / Drawing ────────────────────────────────────────────────
    HUD_FONT_SIZE = 0.40
    HUD_FONT_SIZE_SMALL = 0.36
    HUD_FONT_SIZE_TINY = 0.285
    HUD_LINE_HEIGHT = 18
    HUD_MARGIN = 14
    HUD_CORNER_BRACKET_LENGTH = 55
    HUD_MARGIN_FRAME = 10
    RETICLE_INNER = 5
    RETICLE_OUTER = 18
    RETICLE_CIRCLE = 22
    PREDICTION_VEC_SCALE = 5

    # ── UI / Panels ──────────────────────────────────────────────────
    PANEL_TAB_HEIGHT = 36
    PANEL_BUTTON_HEIGHT = 42
    PANEL_SLIDER_HEIGHT_LABEL = 18
    PANEL_SLIDER_HEIGHT_SLIDER = 24

    # ── Rendering ────────────────────────────────────────────────────
    EDGE_LOW_CANNY = 45
    EDGE_HIGH_CANNY = 120
    EDGE_FRAME_WEIGHT = 0.28
    DITHER_SCALE = 0.5
    BAYER_PATTERN = np.array(
        [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]],
        dtype=np.uint8,
    ) * 16

    # ── Update / Timing ──────────────────────────────────────────────
    UPDATE_BASE_FPS = 30
    FPS_SAMPLE_WINDOW = 1.0
    CAMERA_THREAD_SLEEP_OPEN = 0.05
    CAMERA_THREAD_SLEEP_FAIL = 0.01
    CAMERA_THREAD_SLEEP_SUCCESS = 0.001

    # ── Database / Logging ───────────────────────────────────────────
    DB_MAX_SNAPSHOTS_MB = 500       # auto-cleanup old snapshots beyond this
    DB_RETENTION_DAYS = 30          # auto-delete sightings older than this
    DB_SNAPSHOT_FORMAT = "jpg"      # jpg/png
    DB_SNAPSHOT_QUALITY = 85

    # ── Recording ────────────────────────────────────────────────────
    RECORD_FPS = 20
    RECORD_CODEC = "mp4v"           # cv2.VideoWriter fourcc
    RECORD_FORMAT = "mp4"
    RECORD_MAX_MINUTES = 60         # max single recording length

    # ── Color mapping for object classes ─────────────────────────────
    CLASS_COLORS = {
        # Ground
        "person": (255, 255, 255),
        "bicycle": (200, 200, 100),
        "car": (255, 180, 40),
        "motorcycle": (255, 140, 60),
        "bus": (255, 220, 80),
        "train": (180, 180, 255),
        "truck": (255, 200, 100),
        "boat": (50, 150, 255),
        "dog": (255, 200, 180),
        "horse": (200, 150, 100),
        "sheep": (240, 240, 240),
        "cow": (180, 120, 80),
        "cat": (255, 180, 220),
        "backpack": (150, 150, 150),
        "umbrella": (100, 200, 255),
        "handbag": (200, 150, 150),
        # Aerial
        "airplane": (40, 220, 255),
        "bird": (100, 255, 100),
        "drone": (255, 50, 50),
        "helicopter": (255, 100, 50),
        "balloon": (255, 150, 200),
        "kite": (200, 100, 255),
        "blimp": (220, 180, 255),
        "parachute": (255, 255, 150),
        "rocket": (255, 80, 80),
        "satellite": (180, 220, 255),
        "ufo": (255, 0, 255),
        # Fallback
        "unknown": (180, 180, 180),
    }
