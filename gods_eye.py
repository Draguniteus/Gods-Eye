# gods_eye.py
# Gods-Eye // Advanced Target Lock — Android/Pydroid 3 friendly Kivy + OpenCV scanner.
#
# Forked from MINOS - SIGINT UFO Scanner (MIT License, Tyler Vinge 2026).
# Rebranded and UI redesigned with collapsible panel system.
#
# Advanced lock uses:
#     1) Micro-motion reacquire near last target
#     2) Optical-flow point tracking around the lock
#     3) Kalman prediction / smoothing
#     4) Target memory + temporary search hold
#
# Run:
#   python gods_eye.py

import os
import sys
import time
import math
import random
import threading
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from kivy.app import App
from kivy.clock import Clock
from kivy.core.window import Window
from kivy.graphics.texture import Texture
from kivy.metrics import dp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.floatlayout import FloatLayout
from kivy.uix.image import Image
from kivy.uix.label import Label
from kivy.uix.slider import Slider
from kivy.uix.togglebutton import ToggleButton
from kivy.uix.button import Button
from kivy.uix.gridlayout import GridLayout


# ── Platform Detection ────────────────────────────────────────────────
IS_ANDROID = (
    sys.platform.startswith("android")
    or "android" in os.environ.get("PATH", "").lower()
    or "ANDROID_ROOT" in os.environ
)


def _resolve_model_dir():
    """Resolve model directory based on platform."""
    if IS_ANDROID:
        return Path("/storage/emulated/0/Python Projects/models")
    else:
        return Path.home() / "GodsEye" / "models"


def _ensure_model_dir():
    d = _resolve_model_dir()
    d.mkdir(parents=True, exist_ok=True)
    return d


MODEL_DIR = _ensure_model_dir()
YOLO_ONNX_PATH = str(MODEL_DIR / "yolov8n.onnx")


# ── Configuration (all tunable parameters) ───────────────────────────
class Config:
    """Central configuration — edit here instead of hunting magic numbers."""

    # ── Camera ────────────────────────────────────────────────────────
    CAMERA_WIDTH = 640
    CAMERA_HEIGHT = 480
    CAMERA_FPS = 30
    CAMERA_INDEX = 0
    ZOOM_MIN = 1.0
    ZOOM_MAX = 6.0
    ZOOM_DEFAULT = 1.0

    # ── Micro Motion ─────────────────────────────────────────────────
    MOTION_MIN_AREA = 1
    MOTION_THRESHOLD = 6
    MOTION_BLUR = 1
    MOTION_MAX_POINTS = 220
    MOTION_DECAY_SECONDS = 1.20
    MOTION_HISTORY_MAXLEN = 900
    MOTION_SCANLINE_INTERVAL = 8

    # ── Advanced Lock ────────────────────────────────────────────────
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
    FLOW_CONFIDENCE_PER_POINT = 0.35

    # ── YOLO Snap Tag ────────────────────────────────────────────────
    YOLO_INPUT_SIZE = 640
    YOLO_CONF_THRESHOLD = 0.22
    YOLO_NMS_THRESHOLD = 0.45
    YOLO_CROP_PAD = 128
    YOLO_CROP_MIN_SIZE = 96
    YOLO_INSIDE_BONUS = 0.35
    YOLO_DISTANCE_PENALTY = 0.001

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


def request_android_permissions():
    if not IS_ANDROID:
        return
    try:
        from android.permissions import request_permissions, Permission
        request_permissions([
            Permission.CAMERA,
            Permission.READ_EXTERNAL_STORAGE,
            Permission.WRITE_EXTERNAL_STORAGE,
        ])
    except Exception:
        pass


# ── Theme Colors ──────────────────────────────────────────────────────
THEMES = {
    "GREEN":  {"primary": (0, 255, 110),   "secondary": (0, 200, 85),    "dim": (0, 45, 20)},
    "CYAN":   {"primary": (40, 220, 255),  "secondary": (30, 180, 220),  "dim": (10, 40, 50)},
    "AMBER":  {"primary": (255, 180, 40),  "secondary": (220, 150, 30),  "dim": (50, 35, 8)},
    "WHITE":  {"primary": (230, 255, 235), "secondary": (200, 230, 200),  "dim": (35, 50, 35)},
    "RED":    {"primary": (255, 50, 50),   "secondary": (220, 40, 40),   "dim": (50, 10, 10)},
}

CYAN_ACCENT = (40, 220, 255)
AMBER_ACCENT = (255, 180, 40)
RED_ACCENT = (255, 50, 50)

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush"
]


# ── HUD Text Helper ───────────────────────────────────────────────────
def draw_text(img, text, x, y, color, font_size=0.43, shadow=True):
    """Draw text with optional black shadow for readability."""
    if shadow:
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_size, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_size, color, 1, cv2.LINE_AA)


class GodseyeApp(FloatLayout):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        # ── Camera ────────────────────────────────────────────────────
        self.capture = None
        self.running = True
        self.frame = None
        self.frame_lock = threading.Lock()
        self.camera_index = Config.CAMERA_INDEX
        self.actual_camera_fps = Config.CAMERA_FPS

        # ── Theme ─────────────────────────────────────────────────────
        self.theme_name = "GREEN"
        self.theme = THEMES["GREEN"]
        self.overlay_color = self.theme["primary"]

        self.render_mode = "NORMAL"
        self.scanline_enabled = True
        self.mirror = False

        self.camera_zoom = Config.ZOOM_DEFAULT
        self.camera_zoom_max = Config.ZOOM_MAX

        # ── Camera Controls ───────────────────────────────────────────
        self.manual_focus_enabled = False
        self.focus_value = 0
        self.focus_status = "FOCUS: AUTO"
        self.exposure_locked = False
        self.white_balance_locked = False
        self.camera_status = "CAM CTRL: AUTO"

        # ── Micro Motion ──────────────────────────────────────────────
        self.ufo_scan_enabled = True
        self.motion_min_area = Config.MOTION_MIN_AREA
        self.motion_threshold = Config.MOTION_THRESHOLD
        self.motion_blur = Config.MOTION_BLUR
        self.motion_max_points = Config.MOTION_MAX_POINTS
        self.motion_decay_seconds = Config.MOTION_DECAY_SECONDS
        self.prev_motion_gray = None
        self.motion_history = deque(maxlen=Config.MOTION_HISTORY_MAXLEN)
        self.last_motion_count = 0
        self.last_motion_area = 0
        self.last_points = []
        self.fps_clock = time.time()
        self.fps_frames = 0
        self.fps = 0.0

        # ── Advanced Lock ─────────────────────────────────────────────
        self.capture_requested = False
        self.target_locked = False
        self.lock_target = None
        self.lock_last_seen = 0.0
        self.lock_lost_seconds = Config.LOCK_LOST_SECONDS
        self.lock_search_radius = Config.LOCK_SEARCH_RADIUS
        self.capture_radius = Config.CAPTURE_RADIUS
        self.lock_box_color = CYAN_ACCENT
        self.lock_status = "RETICLE READY"
        self.track_confidence = 0.0

        # ── Stabilization / Prediction ────────────────────────────────
        self.kalman = self.create_kalman()
        self.kalman_ready = False
        self.pred_x = 0.0
        self.pred_y = 0.0
        self.vel_x = 0.0
        self.vel_y = 0.0
        self.prev_track_gray = None
        self.flow_points = None
        self.flow_enabled = True
        self.flow_radius = Config.FLOW_RADIUS
        self.target_memory = {
            "color": None,
            "brightness": 0.0,
            "area": 1,
            "last_box": None,
        }

        # ── Kalman Tuning (Phase 1) ──────────────────────────────────
        self.kalman_process_noise = Config.KALMAN_PROCESS_NOISE
        self.kalman_measurement_noise = Config.KALMAN_MEASUREMENT_NOISE

        # ── YOLO Snap Tag ─────────────────────────────────────────────
        self.yolo_enabled = True
        self.yolo_net = None
        self.yolo_loaded = False
        self.yolo_status = "YOLO: LOADING"
        self.yolo_input_size = Config.YOLO_INPUT_SIZE
        self.yolo_conf_threshold = Config.YOLO_CONF_THRESHOLD
        self.yolo_nms_threshold = Config.YOLO_NMS_THRESHOLD
        self.yolo_crop_pad = Config.YOLO_CROP_PAD
        self.snap_tag_pending = False
        self.snap_tag_done = False
        self.snap_label = "UNSCANNED"
        self.snap_conf = 0.0
        self.snap_box = None
        self.snap_crop_rect = None
        self.load_yolo()

        # ── Inspector / Radar ─────────────────────────────────────────
        self.inspector_enabled = True
        self.inspector_crop_half = Config.INSPECTOR_CROP_HALF
        self.radar_enabled = True
        self.radar_sweep_angle = 0.0
        self.radar_blips = deque(maxlen=Config.RADAR_BLIP_MAXLEN)
        self.radar_decay_seconds = Config.RADAR_DECAY_SECONDS
        self.radar_radius = Config.RADAR_RADIUS
        self.radar_margin = Config.RADAR_MARGIN

        # ── Collapsible Panel System ──────────────────────────────────
        self.active_panel = None
        self.panel_widgets = {}

        # ── Build UI ──────────────────────────────────────────────────
        self.image = Image(size_hint=(1, 1), allow_stretch=True, keep_ratio=True)
        self.add_widget(self.image)

        platform_label = "ANDROID" if IS_ANDROID else f"DESKTOP ({sys.platform})"
        self.status = Label(
            text=f"GODS-EYE // {platform_label} // ADVANCED TARGET LOCK",
            size_hint=(1, None),
            height=dp(26),
            pos_hint={"x": 0, "top": 1},
            color=(0, 1, 0.42, 1),
            font_size=dp(13),
            bold=True,
        )
        self.add_widget(self.status)

        self._build_panel_system()

        request_android_permissions()
        self.start_camera()
        Clock.schedule_interval(self.update, 1.0 / Config.UPDATE_BASE_FPS)

    # ── Panel System Builder ──────────────────────────────────────────
    def _build_panel_system(self):
        self.controls_root = BoxLayout(
            orientation="vertical",
            size_hint=(1, None),
            height=dp(Config.PANEL_TAB_HEIGHT),
            pos_hint={"x": 0, "y": 0},
            spacing=0,
            padding=[0, 0, 0, 0],
        )
        self.add_widget(self.controls_root)

        self.tab_bar = GridLayout(
            cols=4,
            size_hint=(1, None),
            height=dp(Config.PANEL_TAB_HEIGHT),
            spacing=dp(2),
            padding=[dp(4), dp(2), dp(4), dp(2)],
        )
        self.controls_root.add_widget(self.tab_bar)

        tab_defs = [
            ("TRACK", "CAPTURE \u2022 LOCK \u2022 YOLO \u2022 FLOW"),
            ("DISPLAY", "MODE \u2022 RADAR \u2022 THEME \u2022 MIRROR"),
            ("CAMERA", "FOCUS \u2022 EXPOSURE \u2022 WB \u2022 ZOOM"),
            ("SENSITIVITY", "THRESHOLD \u2022 AREA \u2022 RADII \u2022 KALMAN"),
        ]
        for name, desc in tab_defs:
            btn = Button(
                text=name,
                font_size=dp(12),
                bold=True,
                background_color=(0.0, 0.2, 0.1, 1),
                size_hint=(1, 1),
            )
            btn.bind(on_press=self._toggle_panel)
            btn.panel_name = name
            btn.panel_desc = desc
            self.tab_bar.add_widget(btn)

        self.panel_containers = {}
        for name, _ in tab_defs:
            container = BoxLayout(
                orientation="vertical",
                size_hint=(1, None),
                height=dp(0),
                opacity=0,
                spacing=dp(2),
                padding=[dp(6), dp(4), dp(6), dp(4)],
            )
            self.panel_containers[name] = container
            self.controls_root.add_widget(container)
            self.panel_widgets[name] = []

        self._build_track_panel()
        self._build_display_panel()
        self._build_camera_panel()
        self._build_sensitivity_panel()

    def _toggle_panel(self, btn):
        name = btn.panel_name
        if self.active_panel == name:
            self._close_panel(name)
            self.active_panel = None
        else:
            if self.active_panel:
                self._close_panel(self.active_panel)
            self._open_panel(name)
            self.active_panel = name

    def _open_panel(self, name):
        container = self.panel_containers[name]
        content_height = sum(dp(w.height) for w in container.children) + dp(8)
        container.height = content_height
        container.opacity = 1
        self.controls_root.height = dp(Config.PANEL_TAB_HEIGHT) + content_height
        for child in self.tab_bar.children:
            if hasattr(child, "panel_name"):
                child.background_color = (0.0, 0.35, 0.16, 1) if child.panel_name == name else (0.08, 0.08, 0.08, 1)
                child.bold = child.panel_name == name

    def _close_panel(self, name):
        container = self.panel_containers[name]
        container.height = dp(0)
        container.opacity = 0
        self.controls_root.height = dp(Config.PANEL_TAB_HEIGHT)
        for child in self.tab_bar.children:
            if hasattr(child, "panel_name"):
                child.background_color = (0.08, 0.08, 0.08, 1)
                child.bold = False

    def _add_to_panel(self, panel_name, widget):
        self.panel_containers[panel_name].add_widget(widget)
        self.panel_widgets[panel_name].append(widget)

    def _make_button_row(self, panel_name, buttons):
        row = GridLayout(
            cols=len(buttons),
            size_hint=(1, None),
            height=dp(Config.PANEL_BUTTON_HEIGHT),
            spacing=dp(3),
        )
        for btn in buttons:
            btn.font_size = dp(10)
            row.add_widget(btn)
        self._add_to_panel(panel_name, row)
        return row

    def _make_slider_row(self, panel_name, attr_name, label_text, min_v, max_v, value, step, callback):
        label = Label(
            text=label_text,
            size_hint=(1, None),
            height=dp(Config.PANEL_SLIDER_HEIGHT_LABEL),
            color=self.overlay_color,
            font_size=dp(10),
        )
        slider = Slider(
            min=min_v, max=max_v, value=value, step=step,
            size_hint=(1, None),
            height=dp(Config.PANEL_SLIDER_HEIGHT_SLIDER),
        )
        slider.bind(value=callback)
        setattr(self, attr_name + "_label", label)
        setattr(self, attr_name + "_slider", slider)
        self._add_to_panel(panel_name, label)
        self._add_to_panel(panel_name, slider)

    def _build_track_panel(self):
        self.btn_capture = Button(
            text="CAPTURE\nRETICLE",
            font_size=dp(10),
            background_color=(0.0, 0.35, 0.16, 1),
        )
        self.btn_capture.bind(on_press=self.request_reticle_capture)

        self.btn_unlock = Button(text="UNLOCK\nTARGET", font_size=dp(10))
        self.btn_unlock.bind(on_press=self.unlock_target)

        self.btn_yolo = ToggleButton(text="SNAP\nYOLO", state="down", font_size=dp(10))
        self.btn_yolo.bind(on_press=self.toggle_yolo)

        self.btn_flow = ToggleButton(text="FLOW\nON", state="down", font_size=dp(10))
        self.btn_flow.bind(on_press=self.toggle_flow)

        self._make_button_row("TRACK", [self.btn_capture, self.btn_unlock, self.btn_yolo, self.btn_flow])

    def _build_display_panel(self):
        self.btn_render = Button(text="MODE\nNORMAL", font_size=dp(10))
        self.btn_render.bind(on_press=self.cycle_render)

        self.btn_radar = ToggleButton(text="RADAR\nON", state="down", font_size=dp(10))
        self.btn_radar.bind(on_press=self.toggle_radar)

        self.btn_ufo = ToggleButton(text="UFO\nSCAN", state="down", font_size=dp(10))
        self.btn_ufo.bind(on_press=self.toggle_ufo)

        self.btn_scanline = ToggleButton(text="SCAN\nLINES", state="down", font_size=dp(10))
        self.btn_scanline.bind(on_press=self.toggle_scanlines)

        self._make_button_row("DISPLAY", [self.btn_render, self.btn_radar, self.btn_ufo, self.btn_scanline])

        self.btn_mirror = ToggleButton(text="MIRROR\nOFF", state="normal", font_size=dp(10))
        self.btn_mirror.bind(on_press=self.toggle_mirror)

        self.btn_theme = Button(text="THEME\nGREEN", font_size=dp(10))
        self.btn_theme.bind(on_press=self.cycle_theme)

        self._make_button_row("DISPLAY", [self.btn_mirror, self.btn_theme])

    def _build_camera_panel(self):
        self.btn_focus = ToggleButton(text="FOCUS\nAUTO", state="normal", font_size=dp(10))
        self.btn_focus.bind(on_press=self.toggle_manual_focus)

        self.btn_exp_lock = ToggleButton(text="EXP\nLOCK", state="normal", font_size=dp(10))
        self.btn_exp_lock.bind(on_press=self.toggle_exposure_lock)

        self.btn_wb_lock = ToggleButton(text="WB\nLOCK", state="normal", font_size=dp(10))
        self.btn_wb_lock.bind(on_press=self.toggle_white_balance_lock)

        self._make_button_row("CAMERA", [self.btn_focus, self.btn_exp_lock, self.btn_wb_lock])

        self._make_slider_row("CAMERA", "camera_zoom",
            f"CAMERA ZOOM: {self.camera_zoom:.1f}x",
            Config.ZOOM_MIN, Config.ZOOM_MAX, self.camera_zoom, 0.1, self.on_camera_zoom)

        self._make_slider_row("CAMERA", "focus",
            f"MANUAL FOCUS: AUTO",
            0, 255, self.focus_value, 1, self.on_focus)

    def _build_sensitivity_panel(self):
        self._make_slider_row("SENSITIVITY", "threshold",
            f"SENS / THRESHOLD: {self.motion_threshold}",
            1, 60, self.motion_threshold, 1, self.on_threshold)

        self._make_slider_row("SENSITIVITY", "area",
            f"MIN MOTION AREA: {self.motion_min_area}px",
            1, 80, self.motion_min_area, 1, self.on_area)

        self._make_slider_row("SENSITIVITY", "points",
            f"MAX POINTS: {self.motion_max_points}",
            25, 500, self.motion_max_points, 5, self.on_points)

        self._make_slider_row("SENSITIVITY", "capture_radius",
            f"RETICLE CAPTURE RADIUS: {self.capture_radius}px",
            20, 180, self.capture_radius, 5, self.on_capture_radius)

        self._make_slider_row("SENSITIVITY", "lock_radius",
            f"LOCK SEARCH RADIUS: {self.lock_search_radius}px",
            15, 220, self.lock_search_radius, 5, self.on_lock_radius)

        self._make_slider_row("SENSITIVITY", "flow_radius",
            f"OPTICAL FLOW RADIUS: {self.flow_radius}px",
            12, 80, self.flow_radius, 2, self.on_flow_radius)

        self._make_slider_row("SENSITIVITY", "yolo_crop_pad",
            f"YOLO SNAP CROP PAD: {self.yolo_crop_pad}px",
            50, 260, self.yolo_crop_pad, 5, self.on_yolo_crop_pad)

        # ── Kalman Tuning Sliders (Phase 1) ──────────────────────────
        self._make_slider_row("SENSITIVITY", "kalman_process_noise",
            f"KALMAN PROCESS NOISE: {self.kalman_process_noise:.3f}",
            0.001, 0.1, self.kalman_process_noise, 0.001, self.on_kalman_process_noise)

        self._make_slider_row("SENSITIVITY", "kalman_measurement_noise",
            f"KALMAN MEASUREMENT NOISE: {self.kalman_measurement_noise:.3f}",
            0.05, 2.0, self.kalman_measurement_noise, 0.05, self.on_kalman_measurement_noise)

    # ── Kalman ────────────────────────────────────────────────────────
    def create_kalman(self):
        k = cv2.KalmanFilter(4, 2)
        k.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        k.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        k.processNoiseCov = np.eye(4, dtype=np.float32) * self.kalman_process_noise
        k.measurementNoiseCov = np.eye(2, dtype=np.float32) * self.kalman_measurement_noise
        k.errorCovPost = np.eye(4, dtype=np.float32) * Config.KALMAN_ERROR_COV_POST
        return k

    def reset_kalman(self, x, y):
        self.kalman = self.create_kalman()
        self.kalman.statePre = np.array([[x], [y], [0], [0]], np.float32)
        self.kalman.statePost = np.array([[x], [y], [0], [0]], np.float32)
        self.kalman_ready = True
        self.pred_x = float(x)
        self.pred_y = float(y)
        self.vel_x = 0.0
        self.vel_y = 0.0

    def kalman_predict(self):
        if not self.kalman_ready:
            return self.pred_x, self.pred_y
        pred = self.kalman.predict()
        self.pred_x = float(pred[0])
        self.pred_y = float(pred[1])
        self.vel_x = float(pred[2])
        self.vel_y = float(pred[3])
        return self.pred_x, self.pred_y

    def kalman_correct(self, x, y):
        if not self.kalman_ready:
            self.reset_kalman(x, y)
            return x, y
        meas = np.array([[np.float32(x)], [np.float32(y)]])
        corrected = self.kalman.correct(meas)
        self.pred_x = float(corrected[0])
        self.pred_y = float(corrected[1])
        self.vel_x = float(corrected[2])
        self.vel_y = float(corrected[3])
        return self.pred_x, self.pred_y

    # ── Kalman Tuning Callbacks (Phase 1) ────────────────────────────
    def on_kalman_process_noise(self, _, value):
        self.kalman_process_noise = float(value)
        self.kalman_process_noise_label.text = f"KALMAN PROCESS NOISE: {self.kalman_process_noise:.3f}"
        # Recreate filter with new params if active
        if self.kalman_ready and self.lock_target is not None:
            self.kalman.processNoiseCov = np.eye(4, dtype=np.float32) * self.kalman_process_noise

    def on_kalman_measurement_noise(self, _, value):
        self.kalman_measurement_noise = float(value)
        self.kalman_measurement_noise_label.text = f"KALMAN MEASUREMENT NOISE: {self.kalman_measurement_noise:.3f}"
        if self.kalman_ready and self.lock_target is not None:
            self.kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * self.kalman_measurement_noise

    # ── YOLO ──────────────────────────────────────────────────────────
    def load_yolo(self):
        try:
            if not os.path.exists(YOLO_ONNX_PATH):
                self.yolo_loaded = False
                self.yolo_net = None
                self.yolo_status = "YOLO: MODEL MISSING"
                return
            self.yolo_net = cv2.dnn.readNetFromONNX(YOLO_ONNX_PATH)
            try:
                self.yolo_net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                self.yolo_net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            except Exception:
                pass
            self.yolo_loaded = True
            self.yolo_status = "YOLO: READY / SNAP ONLY"
        except Exception as exc:
            self.yolo_loaded = False
            self.yolo_net = None
            self.yolo_status = f"YOLO: LOAD FAIL {type(exc).__name__}"

    # ── Camera ────────────────────────────────────────────────────────
    def start_camera(self):
        self.capture = cv2.VideoCapture(self.camera_index)
        try:
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, Config.CAMERA_WIDTH)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.CAMERA_HEIGHT)
            self.capture.set(cv2.CAP_PROP_FPS, Config.CAMERA_FPS)
            # Read back actual FPS if supported (Phase 1)
            reported_fps = self.capture.get(cv2.CAP_PROP_FPS)
            if reported_fps > 0:
                self.actual_camera_fps = reported_fps
        except Exception:
            pass

        try:
            cur_focus = self.capture.get(cv2.CAP_PROP_FOCUS)
            if cur_focus >= 0:
                self.focus_value = int(max(0, min(255, cur_focus)))
                self.focus_slider.value = self.focus_value
        except Exception:
            pass

        t = threading.Thread(target=self.camera_loop, daemon=True)
        t.start()

    def camera_loop(self):
        consecutive_failures = 0
        max_consecutive_failures = 30  # ~1.5 seconds at 20fps fail rate
        while self.running:
            if self.capture is None or not self.capture.isOpened():
                consecutive_failures += 1
                if consecutive_failures >= max_consecutive_failures:
                    # Attempt camera restart (Phase 1 error recovery)
                    self._restart_camera()
                    consecutive_failures = 0
                time.sleep(Config.CAMERA_THREAD_SLEEP_OPEN)
                continue
            ok, frame = self.capture.read()
            if not ok or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= max_consecutive_failures:
                    self._restart_camera()
                    consecutive_failures = 0
                time.sleep(Config.CAMERA_THREAD_SLEEP_FAIL)
                continue
            consecutive_failures = 0  # reset on success
            if self.mirror:
                frame = cv2.flip(frame, 1)
            with self.frame_lock:
                self.frame = frame
            time.sleep(Config.CAMERA_THREAD_SLEEP_SUCCESS)

    def _restart_camera(self):
        """Attempt to restart the camera after consecutive failures (Phase 1)."""
        try:
            if self.capture is not None:
                self.capture.release()
        except Exception:
            pass
        try:
            self.capture = cv2.VideoCapture(self.camera_index)
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, Config.CAMERA_WIDTH)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.CAMERA_HEIGHT)
            self.capture.set(cv2.CAP_PROP_FPS, Config.CAMERA_FPS)
        except Exception:
            pass

    def apply_focus_value(self):
        if self.capture is None:
            return
        try:
            if self.manual_focus_enabled:
                self.capture.set(cv2.CAP_PROP_AUTOFOCUS, 0)
                ok = self.capture.set(cv2.CAP_PROP_FOCUS, float(self.focus_value))
                readback = self.capture.get(cv2.CAP_PROP_FOCUS)
                self.focus_status = f"FOCUS: MANUAL {self.focus_value}"
                if ok and readback is not None and readback >= 0:
                    self.focus_status += f" / CAM {readback:.0f}"
            else:
                self.capture.set(cv2.CAP_PROP_AUTOFOCUS, 1)
                self.focus_status = "FOCUS: AUTO"
        except Exception as exc:
            self.focus_status = f"FOCUS: DRIVER IGNORED ({type(exc).__name__})"

    def apply_camera_locks(self):
        if self.capture is None:
            return
        notes = []
        try:
            if self.exposure_locked:
                self.capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
                notes.append("EXP LOCK")
            else:
                self.capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
                notes.append("EXP AUTO")
        except Exception:
            notes.append("EXP ?")

        try:
            if self.white_balance_locked:
                self.capture.set(cv2.CAP_PROP_AUTO_WB, 0)
                notes.append("WB LOCK")
            else:
                self.capture.set(cv2.CAP_PROP_AUTO_WB, 1)
                notes.append("WB AUTO")
        except Exception:
            notes.append("WB ?")

        self.camera_status = "CAM CTRL: " + " / ".join(notes)

    # ── Control Handlers ──────────────────────────────────────────────
    def toggle_yolo(self, *_):
        self.yolo_enabled = self.btn_yolo.state == "down"
        self.btn_yolo.text = "SNAP\nYOLO" if self.yolo_enabled else "YOLO\nOFF"
        if self.yolo_enabled and not self.yolo_loaded:
            self.load_yolo()
        if not self.yolo_enabled:
            self.yolo_status = "YOLO: OFF"

    def toggle_flow(self, *_):
        self.flow_enabled = self.btn_flow.state == "down"
        self.btn_flow.text = "FLOW\nON" if self.flow_enabled else "FLOW\nOFF"
        self.flow_points = None
        self.prev_track_gray = None

    def toggle_exposure_lock(self, *_):
        self.exposure_locked = self.btn_exp_lock.state == "down"
        self.btn_exp_lock.text = "EXP\nLOCK" if self.exposure_locked else "EXP\nAUTO"
        self.apply_camera_locks()
        self.prev_motion_gray = None

    def toggle_white_balance_lock(self, *_):
        self.white_balance_locked = self.btn_wb_lock.state == "down"
        self.btn_wb_lock.text = "WB\nLOCK" if self.white_balance_locked else "WB\nAUTO"
        self.apply_camera_locks()
        self.prev_motion_gray = None

    def request_reticle_capture(self, *_):
        self.capture_requested = True
        self.lock_status = "CAPTURE ARMED: CENTER RETICLE"
        self.btn_capture.text = "CAPTURE\nARMED"

    def unlock_target(self, *_):
        self.target_locked = False
        self.lock_target = None
        self.capture_requested = False
        self.lock_status = "RETICLE READY"
        self.btn_capture.text = "CAPTURE\nRETICLE"
        self.kalman_ready = False
        self.track_confidence = 0.0
        self.flow_points = None
        self.prev_track_gray = None
        self.snap_tag_pending = False
        self.snap_tag_done = False
        self.snap_label = "UNSCANNED"
        self.snap_conf = 0.0
        self.snap_box = None
        self.snap_crop_rect = None
        if self.yolo_enabled:
            self.yolo_status = "YOLO: READY / SNAP ONLY" if self.yolo_loaded else "YOLO: MODEL MISSING"

    def toggle_manual_focus(self, *_):
        self.manual_focus_enabled = self.btn_focus.state == "down"
        self.btn_focus.text = "FOCUS\nMAN" if self.manual_focus_enabled else "FOCUS\nAUTO"
        self.apply_focus_value()

    def toggle_ufo(self, *_):
        self.ufo_scan_enabled = self.btn_ufo.state == "down"
        self.btn_ufo.text = "UFO\nSCAN" if self.ufo_scan_enabled else "UFO\nOFF"
        self.prev_motion_gray = None
        self.motion_history.clear()
        self.unlock_target()

    def toggle_scanlines(self, *_):
        self.scanline_enabled = self.btn_scanline.state == "down"

    def toggle_radar(self, *_):
        self.radar_enabled = self.btn_radar.state == "down"
        self.btn_radar.text = "RADAR\nON" if self.radar_enabled else "RADAR\nOFF"
        if not self.radar_enabled:
            self.radar_blips.clear()

    def toggle_mirror(self, *_):
        self.mirror = self.btn_mirror.state == "down"
        self.btn_mirror.text = "MIRROR\nON" if self.mirror else "MIRROR\nOFF"
        self.prev_motion_gray = None
        self.unlock_target()

    def cycle_render(self, *_):
        modes = ["NORMAL", "EDGE", "THERMAL", "DITHER"]
        self.render_mode = modes[(modes.index(self.render_mode) + 1) % len(modes)]
        self.btn_render.text = "MODE\n" + self.render_mode

    def cycle_theme(self, *_):
        names = list(THEMES.keys())
        idx = names.index(self.theme_name)
        self.theme_name = names[(idx + 1) % len(names)]
        self.theme = THEMES[self.theme_name]
        self.overlay_color = self.theme["primary"]
        self.btn_theme.text = f"THEME\n{self.theme_name}"
        self.status.color = (*self.overlay_color[:3], 1.0)
        for panel_name in self.panel_widgets:
            for w in self.panel_widgets[panel_name]:
                if isinstance(w, Label):
                    w.color = (*self.overlay_color[:3], 1.0)

    # ── Slider Callbacks ──────────────────────────────────────────────
    def on_threshold(self, _, value):
        self.motion_threshold = int(value)
        self.threshold_label.text = f"SENS / THRESHOLD: {self.motion_threshold}"

    def on_area(self, _, value):
        self.motion_min_area = int(value)
        self.area_label.text = f"MIN MOTION AREA: {self.motion_min_area}px"

    def on_points(self, _, value):
        self.motion_max_points = int(value)
        self.points_label.text = f"MAX POINTS: {self.motion_max_points}"

    def on_focus(self, _, value):
        self.focus_value = int(value)
        if self.manual_focus_enabled:
            self.apply_focus_value()
        else:
            self.focus_label.text = f"MANUAL FOCUS: {self.focus_value}  | enable FOCUS first"

    def on_camera_zoom(self, _, value):
        self.camera_zoom = max(Config.ZOOM_MIN, float(value))
        self.camera_zoom_label.text = f"CAMERA ZOOM: {self.camera_zoom:.1f}x"
        self.prev_motion_gray = None
        self.unlock_target()

    def on_capture_radius(self, _, value):
        self.capture_radius = int(value)
        self.capture_radius_label.text = f"RETICLE CAPTURE RADIUS: {self.capture_radius}px"

    def on_lock_radius(self, _, value):
        self.lock_search_radius = int(value)
        self.lock_radius_label.text = f"LOCK SEARCH RADIUS: {self.lock_search_radius}px"

    def on_flow_radius(self, _, value):
        self.flow_radius = int(value)
        self.flow_radius_label.text = f"OPTICAL FLOW RADIUS: {self.flow_radius}px"

    def on_yolo_crop_pad(self, _, value):
        self.yolo_crop_pad = int(value)
        self.yolo_crop_pad_label.text = f"YOLO SNAP CROP PAD: {self.yolo_crop_pad}px"

    # ── Frame Processing ──────────────────────────────────────────────
    def apply_camera_zoom(self, frame):
        z = max(Config.ZOOM_MIN, float(self.camera_zoom))
        if z <= 1.01:
            return frame
        h, w = frame.shape[:2]
        crop_w = max(8, int(w / z))
        crop_h = max(8, int(h / z))
        x1 = max(0, (w - crop_w) // 2)
        y1 = max(0, (h - crop_h) // 2)
        x2 = min(w, x1 + crop_w)
        y2 = min(h, y1 + crop_h)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return frame
        return cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)

    def render_base(self, frame):
        if self.render_mode == "NORMAL":
            return frame.copy()
        if self.render_mode == "EDGE":
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, Config.EDGE_LOW_CANNY, Config.EDGE_HIGH_CANNY)
            out = np.zeros_like(frame)
            out[:, :, 1] = edges
            out[:, :, 0] = edges // 5
            return cv2.addWeighted(frame, Config.EDGE_FRAME_WEIGHT, out, 1.0, 0)
        if self.render_mode == "THERMAL":
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            eq = cv2.equalizeHist(gray)
            return cv2.applyColorMap(eq, cv2.COLORMAP_TURBO)
        if self.render_mode == "DITHER":
            small = cv2.resize(frame, (0, 0), fx=Config.DITHER_SCALE, fy=Config.DITHER_SCALE)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            tile = np.tile(Config.BAYER_PATTERN, (gray.shape[0] // 4 + 1, gray.shape[1] // 4 + 1))[:gray.shape[0], :gray.shape[1]]
            d = (gray > tile).astype(np.uint8) * 255
            out = np.zeros((gray.shape[0], gray.shape[1], 3), dtype=np.uint8)
            out[:, :, 1] = d
            out[:, :, 0] = d // 8
            return cv2.resize(out, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
        return frame.copy()

    def detect_micro_motion(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.motion_blur > 1:
            k = self.motion_blur if self.motion_blur % 2 == 1 else self.motion_blur + 1
            gray = cv2.GaussianBlur(gray, (k, k), 0)

        if self.prev_motion_gray is None:
            self.prev_motion_gray = gray
            return []

        diff = cv2.absdiff(self.prev_motion_gray, gray)
        self.prev_motion_gray = gray
        _, mask = cv2.threshold(diff, self.motion_threshold, 255, cv2.THRESH_BINARY)

        kernel = np.ones((1, 1), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

        points = []
        total_area = 0
        for i in range(1, num_labels):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area >= self.motion_min_area:
                cx, cy = centroids[i]
                x = int(cx)
                y = int(cy)
                bw = int(stats[i, cv2.CC_STAT_WIDTH])
                bh = int(stats[i, cv2.CC_STAT_HEIGHT])
                left = int(stats[i, cv2.CC_STAT_LEFT])
                top = int(stats[i, cv2.CC_STAT_TOP])
                points.append({"x": x, "y": y, "area": area, "box": (left, top, bw, bh)})
                total_area += area

        if len(points) > self.motion_max_points:
            points = random.sample(points, self.motion_max_points)

        self.last_motion_count = len(points)
        self.last_motion_area = total_area
        self.last_points = points
        now = time.time()
        for p in points:
            self.motion_history.append((p["x"], p["y"], p["area"], now))

        self.process_advanced_lock(points, frame)
        return points

    # ── Target Lock Processing ────────────────────────────────────────
    def init_target_memory(self, frame, target):
        x, y = int(target["x"]), int(target["y"])
        h, w = frame.shape[:2]
        half = 8
        x1, y1 = max(0, x - half), max(0, y - half)
        x2, y2 = min(w, x + half + 1), min(h, y + half + 1)
        crop = frame[y1:y2, x1:x2]
        if crop.size:
            self.target_memory["color"] = np.mean(crop.reshape(-1, 3), axis=0)
            self.target_memory["brightness"] = float(np.mean(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)))
        self.target_memory["area"] = max(1, int(target.get("area", 1)))
        self.target_memory["last_box"] = target.get("box", (x, y, 1, 1))

    def init_flow_points(self, frame, target):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        x, y = int(target["x"]), int(target["y"])
        h, w = gray.shape[:2]
        r = self.flow_radius
        x1, y1 = max(0, x - r), max(0, y - r)
        x2, y2 = min(w, x + r), min(h, y + r)
        roi = gray[y1:y2, x1:x2]
        pts = None
        if roi.size:
            pts = cv2.goodFeaturesToTrack(
                roi,
                maxCorners=Config.FLOW_MAX_CORNERS,
                qualityLevel=Config.FLOW_QUALITY_LEVEL,
                minDistance=Config.FLOW_MIN_DISTANCE,
                blockSize=Config.FLOW_BLOCK_SIZE,
            )
            if pts is not None:
                pts[:, 0, 0] += x1
                pts[:, 0, 1] += y1
        if pts is None or len(pts) == 0:
            pts = np.array([[[np.float32(x), np.float32(y)]]], dtype=np.float32)
        self.flow_points = pts.astype(np.float32)
        self.prev_track_gray = gray

    def update_optical_flow(self, frame):
        if not self.flow_enabled or self.flow_points is None or self.prev_track_gray is None:
            return None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        try:
            next_pts, status, err = cv2.calcOpticalFlowPyrLK(
                self.prev_track_gray,
                gray,
                self.flow_points,
                None,
                winSize=(Config.FLOW_WINDOW_SIZE, Config.FLOW_WINDOW_SIZE),
                maxLevel=Config.FLOW_MAX_LEVEL,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, Config.FLOW_TERM_MAX_ITER, Config.FLOW_TERM_EPS),
            )
            self.prev_track_gray = gray
            if next_pts is None or status is None:
                return None
            good_new = next_pts[status.flatten() == 1]
            if len(good_new) == 0:
                return None
            self.flow_points = good_new.reshape(-1, 1, 2).astype(np.float32)
            mx = float(np.median(good_new[:, 0]))
            my = float(np.median(good_new[:, 1]))
            return mx, my, min(1.0, len(good_new) / 8.0)
        except Exception:
            return None

    def process_advanced_lock(self, points, frame):
        now = time.time()
        h, w = frame.shape[:2]
        cx = w // 2
        cy = h // 2

        if self.capture_requested:
            candidates = []
            for p in points:
                d = math.hypot(p["x"] - cx, p["y"] - cy)
                if d <= self.capture_radius:
                    score = (self.capture_radius - d) * Config.CAPTURE_SCORE_DISTANCE_WEIGHT + min(Config.CAPTURE_SCORE_AREA_BONUS_CAP, p.get("area", 1))
                    candidates.append((score, p))
            if candidates:
                candidates.sort(key=lambda item: item[0], reverse=True)
                best = candidates[0][1].copy()
                self.lock_target = best
                self.target_locked = True
                self.capture_requested = False
                self.lock_last_seen = now
                self.lock_status = f"LOCKED FROM RETICLE X{best['x']} Y{best['y']} A{best['area']}"
                self.btn_capture.text = "CAPTURE\nRETICLE"
                self.reset_kalman(best["x"], best["y"])
                self.init_target_memory(frame, best)
                self.init_flow_points(frame, best)
                self.track_confidence = 1.0
                self.snap_tag_pending = bool(self.yolo_enabled)
                self.snap_tag_done = False
                self.snap_label = "SNAP PENDING"
                self.snap_conf = 0.0
                self.snap_box = None
                self.snap_crop_rect = None
                self.yolo_status = "YOLO: SNAP QUEUED"
            else:
                self.lock_status = "CAPTURE ARMED: NO MOTION IN RETICLE"

        if not self.target_locked or self.lock_target is None:
            return

        px, py = self.kalman_predict()
        measurement = None
        confidence = 0.0
        source = "PREDICT"

        # 1) Optical flow measurement
        flow = self.update_optical_flow(frame)
        if flow is not None:
            fx, fy, fc = flow
            if math.hypot(fx - px, fy - py) <= self.lock_search_radius * 1.7:
                measurement = (fx, fy)
                confidence = max(confidence, 0.55 + 0.35 * fc)
                source = "FLOW"

        # 2) Motion reacquire near predicted target
        candidates = []
        for p in points:
            d_pred = math.hypot(p["x"] - px, p["y"] - py)
            d_last = math.hypot(p["x"] - self.lock_target["x"], p["y"] - self.lock_target["y"])
            if d_pred <= self.lock_search_radius or d_last <= self.lock_search_radius:
                area_bonus = min(Config.MOTION_REACQUIRE_AREA_BONUS_CAP, p.get("area", 1))
                score = (self.lock_search_radius - min(d_pred, d_last)) * Config.MOTION_REACQUIRE_SCORE_WEIGHT + area_bonus
                candidates.append((score, p))
        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            best = candidates[0][1]
            if measurement is not None:
                mx = measurement[0] * Config.FLOW_MOTION_BLEND_WEIGHT + best["x"] * (1.0 - Config.FLOW_MOTION_BLEND_WEIGHT)
                my = measurement[1] * Config.FLOW_MOTION_BLEND_WEIGHT + best["y"] * (1.0 - Config.FLOW_MOTION_BLEND_WEIGHT)
                confidence = max(confidence, 0.88)
                source = "FLOW+MOTION"
            else:
                mx, my = best["x"], best["y"]
                confidence = max(confidence, 0.74)
                source = "MOTION"
            measurement = (mx, my)
            updated_box = best.get("box", self.lock_target.get("box", (int(mx), int(my), 1, 1)))
            updated_area = best.get("area", self.lock_target.get("area", 1))
        else:
            updated_box = self.lock_target.get("box", (int(px), int(py), 1, 1))
            updated_area = self.lock_target.get("area", 1)

        if measurement is not None:
            sx, sy = self.kalman_correct(measurement[0], measurement[1])
            self.lock_last_seen = now
            self.track_confidence = min(1.0, self.track_confidence * Config.TRACK_CONFIDENCE_SMOOTH_DOWN + confidence * Config.TRACK_CONFIDENCE_SMOOTH_UP)
            self.lock_target = {
                "x": int(sx),
                "y": int(sy),
                "area": int(updated_area),
                "box": updated_box,
            }
            if self.flow_points is None or len(self.flow_points) < Config.FLOW_MIN_GOOD_POINTS:
                self.init_flow_points(frame, self.lock_target)
            self.lock_status = f"ADV LOCK {source} X{int(sx)} Y{int(sy)} CONF {self.track_confidence:.2f}"
        else:
            age = now - self.lock_last_seen
            self.track_confidence = max(0.0, self.track_confidence * Config.TRACK_CONFIDENCE_DECAY_MULT - Config.TRACK_CONFIDENCE_DECAY_RATE)
            self.lock_target = {
                "x": int(px),
                "y": int(py),
                "area": int(updated_area),
                "box": updated_box,
            }
            self.lock_status = f"TARGET MEMORY / SEARCHING {age:.1f}s CONF {self.track_confidence:.2f}"
            if age > self.lock_lost_seconds and self.track_confidence < Config.LOCK_CONFIDENCE_LOST:
                self.target_locked = False
                self.lock_target = None
                self.kalman_ready = False
                self.lock_status = "TARGET LOST - RETICLE READY"
                self.flow_points = None
                self.snap_tag_pending = False

    # ── YOLO Snap ─────────────────────────────────────────────────────
    def get_target_crop_rect(self, frame, target, pad=None):
        h, w = frame.shape[:2]
        x = int(target.get("x", w // 2))
        y = int(target.get("y", h // 2))
        left, top, bw, bh = target.get("box", (x, y, 1, 1))
        pad = self.yolo_crop_pad if pad is None else int(pad)
        x1 = max(0, min(left, x) - pad)
        y1 = max(0, min(top, y) - pad)
        x2 = min(w, max(left + max(1, bw), x) + pad)
        y2 = min(h, max(top + max(1, bh), y) + pad)
        min_size = Config.YOLO_CROP_MIN_SIZE
        if x2 - x1 < min_size:
            extra = (min_size - (x2 - x1)) // 2
            x1 = max(0, x1 - extra)
            x2 = min(w, x2 + extra)
        if y2 - y1 < min_size:
            extra = (min_size - (y2 - y1)) // 2
            y1 = max(0, y1 - extra)
            y2 = min(h, y2 + extra)
        return int(x1), int(y1), int(x2), int(y2)

    def parse_yolo_output(self, output, crop_w, crop_h):
        out = output[0] if isinstance(output, (tuple, list)) else output
        out = np.squeeze(out)
        if out.ndim != 2:
            return []
        if out.shape[0] < out.shape[1] and out.shape[0] in (84, 85, 116):
            out = out.T

        detections = []
        x_factor = crop_w / float(self.yolo_input_size)
        y_factor = crop_h / float(self.yolo_input_size)
        for row in out:
            if row.shape[0] < 6:
                continue
            scores = row[4:]
            class_id = int(np.argmax(scores))
            conf = float(scores[class_id])
            if conf < self.yolo_conf_threshold:
                continue
            cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            x1 = int((cx - bw / 2) * x_factor)
            y1 = int((cy - bh / 2) * y_factor)
            x2 = int((cx + bw / 2) * x_factor)
            y2 = int((cy + bh / 2) * y_factor)
            x1 = max(0, min(crop_w - 1, x1))
            y1 = max(0, min(crop_h - 1, y1))
            x2 = max(0, min(crop_w - 1, x2))
            y2 = max(0, min(crop_h - 1, y2))
            detections.append((x1, y1, x2, y2, conf, class_id))

        if not detections:
            return []
        boxes = [[x1, y1, max(1, x2 - x1), max(1, y2 - y1)] for x1, y1, x2, y2, conf, class_id in detections]
        scores = [conf for x1, y1, x2, y2, conf, class_id in detections]
        idxs = cv2.dnn.NMSBoxes(boxes, scores, self.yolo_conf_threshold, self.yolo_nms_threshold)
        if idxs is None or len(idxs) == 0:
            return []
        return [detections[int(i)] for i in np.array(idxs).flatten()]

    def run_yolo_snap_once(self, frame):
        if not self.snap_tag_pending or self.snap_tag_done:
            return
        if not self.yolo_enabled:
            self.snap_label = "YOLO OFF"
            self.snap_tag_done = True
            self.snap_tag_pending = False
            self.yolo_status = "YOLO: OFF / SNAP SKIPPED"
            return
        if not self.target_locked or self.lock_target is None:
            self.snap_tag_pending = False
            return
        if not self.yolo_loaded or self.yolo_net is None:
            self.load_yolo()
            if not self.yolo_loaded:
                self.snap_label = "NO MODEL"
                self.snap_conf = 0.0
                self.snap_tag_done = True
                self.snap_tag_pending = False
                self.yolo_status = "YOLO: MODEL MISSING"
                return

        try:
            target_snapshot = self.lock_target.copy()
            x1, y1, x2, y2 = self.get_target_crop_rect(frame, target_snapshot)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                self.snap_label = "EMPTY CROP"
                self.snap_tag_done = True
                self.snap_tag_pending = False
                self.yolo_status = "YOLO: EMPTY CROP"
                return
            blob = cv2.dnn.blobFromImage(crop, 1.0 / 255.0, (self.yolo_input_size, self.yolo_input_size), swapRB=True, crop=False)
            self.yolo_net.setInput(blob)
            output = self.yolo_net.forward()
            crop_h, crop_w = crop.shape[:2]
            detections = self.parse_yolo_output(output, crop_w, crop_h)
            if not detections:
                self.snap_label = "UNKNOWN"
                self.snap_conf = 0.0
                self.snap_box = None
                self.snap_crop_rect = (x1, y1, x2, y2)
                self.snap_tag_done = True
                self.snap_tag_pending = False
                self.yolo_status = "YOLO SNAP: UNKNOWN / IDLE"
                return
            tx = target_snapshot["x"] - x1
            ty = target_snapshot["y"] - y1
            scored = []
            for dx1, dy1, dx2, dy2, conf, class_id in detections:
                dcx = (dx1 + dx2) / 2.0
                dcy = (dy1 + dy2) / 2.0
                dist = math.hypot(dcx - tx, dcy - ty)
                inside = 1.0 if (dx1 <= tx <= dx2 and dy1 <= ty <= dy2) else 0.0
                score = conf + inside * Config.YOLO_INSIDE_BONUS - dist * Config.YOLO_DISTANCE_PENALTY
                scored.append((score, dx1, dy1, dx2, dy2, conf, class_id))
            scored.sort(key=lambda q: q[0], reverse=True)
            _, dx1, dy1, dx2, dy2, conf, class_id = scored[0]
            label = COCO_CLASSES[class_id] if 0 <= class_id < len(COCO_CLASSES) else f"class_{class_id}"
            self.snap_label = label.upper()
            self.snap_conf = float(conf)
            self.snap_box = (x1 + dx1, y1 + dy1, x1 + dx2, y1 + dy2)
            self.snap_crop_rect = (x1, y1, x2, y2)
            self.snap_tag_done = True
            self.snap_tag_pending = False
            self.yolo_status = f"YOLO SNAP TAGGED: {self.snap_label} {self.snap_conf:.2f} / IDLE"
        except Exception as exc:
            self.snap_label = "YOLO ERROR"
            self.snap_conf = 0.0
            self.snap_box = None
            self.snap_tag_done = True
            self.snap_tag_pending = False
            self.yolo_status = f"YOLO SNAP FAIL: {type(exc).__name__}"

    # ── Drawing Functions ─────────────────────────────────────────────
    def draw_sigint_frame(self, img):
        h, w = img.shape[:2]
        col = self.overlay_color
        margin = Config.HUD_MARGIN_FRAME
        blen = Config.HUD_CORNER_BRACKET_LENGTH
        for a, b in [
            ((margin, margin), (margin + blen, margin)),
            ((margin, margin), (margin, margin + blen)),
            ((w - margin, margin), (w - margin - blen, margin)),
            ((w - margin, margin), (w - margin, margin + blen)),
            ((margin, h - margin), (margin + blen, h - margin)),
            ((margin, h - margin), (margin, h - margin - blen)),
            ((w - margin, h - margin), (w - margin - blen, h - margin)),
            ((w - margin, h - margin), (w - margin, h - margin - blen)),
        ]:
            cv2.line(img, a, b, col, 1)

        cx, cy = w // 2, h // 2
        ret_col = CYAN_ACCENT if self.capture_requested else (self.lock_box_color if self.target_locked else col)
        cv2.line(img, (cx - Config.RETICLE_OUTER, cy), (cx - Config.RETICLE_INNER, cy), ret_col, 1)
        cv2.line(img, (cx + Config.RETICLE_INNER, cy), (cx + Config.RETICLE_OUTER, cy), ret_col, 1)
        cv2.line(img, (cx, cy - Config.RETICLE_OUTER), (cx, cy - Config.RETICLE_INNER), ret_col, 1)
        cv2.line(img, (cx, cy + Config.RETICLE_INNER), (cx, cy + Config.RETICLE_OUTER), ret_col, 1)
        cv2.circle(img, (cx, cy), Config.RETICLE_CIRCLE, ret_col, 1)
        cv2.circle(img, (cx, cy), self.capture_radius, tuple(int(c * 0.45) for c in ret_col), 1)

        if self.scanline_enabled:
            for y in range(0, h, Config.MOTION_SCANLINE_INTERVAL):
                cv2.line(img, (0, y), (w, y), self.theme["dim"], 1)
        return img

    def draw_micro_motion_and_lock(self, img, points):
        h, w = img.shape[:2]
        col = self.overlay_color
        now = time.time()

        fresh = deque(maxlen=Config.MOTION_HISTORY_MAXLEN)
        for x, y, area, ts in self.motion_history:
            age = now - ts
            if age <= self.motion_decay_seconds:
                fresh.append((x, y, area, ts))
                fade = max(0.15, 1.0 - age / self.motion_decay_seconds)
                cv2.circle(img, (x, y), 1 if area <= 3 else 2, tuple(int(c * fade) for c in col), 1)
        self.motion_history = fresh

        for p in points:
            cv2.circle(img, (p["x"], p["y"]), 2 if p["area"] <= 3 else 3, col, 1)

        if self.target_locked and self.lock_target is not None:
            p = self.lock_target
            x, y, area = p["x"], p["y"], p["area"]
            left, top, bw, bh = p.get("box", (x, y, 1, 1))
            pad = 14 if area <= 3 else 9
            vx1 = max(0, int(left - pad))
            vy1 = max(0, int(top - pad))
            vx2 = min(w - 1, int(left + max(1, bw) + pad))
            vy2 = min(h - 1, int(top + max(1, bh) + pad))
            lock_col = self.lock_box_color if self.track_confidence >= Config.LOCK_CONFIDENCE_HIGH else AMBER_ACCENT
            cv2.rectangle(img, (vx1, vy1), (vx2, vy2), lock_col, 2)
            cv2.circle(img, (x, y), 12, lock_col, 1)
            cv2.line(img, (x - Config.RETICLE_OUTER, y), (x - Config.RETICLE_INNER, y), lock_col, 1)
            cv2.line(img, (x + Config.RETICLE_INNER, y), (x + Config.RETICLE_OUTER, y), lock_col, 1)
            cv2.line(img, (x, y - Config.RETICLE_OUTER), (x, y - Config.RETICLE_INNER), lock_col, 1)
            cv2.line(img, (x, y + Config.RETICLE_INNER), (x, y + Config.RETICLE_OUTER), lock_col, 1)

            px = int(x + self.vel_x * Config.PREDICTION_VEC_SCALE)
            py = int(y + self.vel_y * Config.PREDICTION_VEC_SCALE)
            cv2.line(img, (x, y), (px, py), AMBER_ACCENT, 1)
            cv2.circle(img, (px, py), 4, AMBER_ACCENT, 1)

            tag = self.snap_label if self.snap_conf <= 0 else f"{self.snap_label} {self.snap_conf:.2f}"
            label = f"LOCK {self.track_confidence:.2f} // {tag}"
            draw_text(img, label, min(w - 270, x + 8), max(16, y - 10), lock_col, Config.HUD_FONT_SIZE_SMALL)

        if self.snap_box is not None and self.target_locked:
            ax1, ay1, ax2, ay2 = [int(v) for v in self.snap_box]
            cv2.rectangle(img, (ax1, ay1), (ax2, ay2), AMBER_ACCENT, 1)
            txt = f"SNAP TAG: {self.snap_label} {self.snap_conf:.2f}"
            draw_text(img, txt, ax1, max(14, ay1 - 6), AMBER_ACCENT, Config.HUD_FONT_SIZE_SMALL)

        return img

    def draw_target_inspector(self, img, raw_frame):
        h, w = img.shape[:2]
        col = AMBER_ACCENT if self.snap_tag_done else (self.lock_box_color if self.target_locked else self.overlay_color)
        target = self.lock_target if self.target_locked else None
        panel_w, panel_h = Config.INSPECTOR_PANEL_WIDTH, Config.INSPECTOR_PANEL_HEIGHT
        px2, py1 = w - Config.INSPECTOR_MARGIN_RIGHT, Config.INSPECTOR_MARGIN_TOP
        px1 = max(8, px2 - panel_w)
        py2 = min(h - Config.INSPECTOR_MARGIN_BOTTOM, py1 + panel_h)
        if py2 <= py1 + 40:
            return img

        overlay = img.copy()
        cv2.rectangle(overlay, (px1, py1), (px2, py2), self.theme["dim"], -1)
        cv2.addWeighted(overlay, Config.RADAR_OVERLAY_OPACITY, img, 1.0 - Config.RADAR_OVERLAY_OPACITY, 0, img)
        cv2.rectangle(img, (px1, py1), (px2, py2), col, 1)

        title = "LOCK VIEWER"
        draw_text(img, title, px1 + 8, py1 + 17, col, Config.HUD_FONT_SIZE_SMALL)

        if target is None:
            msg = "AIM + CAPTURE"
            draw_text(img, msg, px1 + 28, py1 + 76, col, 0.46)
            return img

        x, y, area = int(target["x"]), int(target["y"]), int(target["area"])
        raw_h, raw_w = raw_frame.shape[:2]
        half = self.inspector_crop_half
        x1, y1 = max(0, x - half), max(0, y - half)
        x2, y2 = min(raw_w, x + half + 1), min(raw_h, y + half + 1)
        crop = raw_frame[y1:y2, x1:x2]
        if crop.size:
            view_w, view_h = panel_w - 18, panel_h - 76
            zoomed = cv2.resize(crop, (view_w, view_h), interpolation=cv2.INTER_NEAREST)
            zx1, zy1 = px1 + Config.INSPECTOR_VIEW_PADDING, py1 + 28
            zx2, zy2 = zx1 + view_w, zy1 + view_h
            img[zy1:zy2, zx1:zx2] = zoomed
            rel_x = (x - x1) / max(1, (x2 - x1 - 1))
            rel_y = (y - y1) / max(1, (y2 - y1 - 1))
            tx = int(zx1 + rel_x * view_w)
            ty = int(zy1 + rel_y * view_h)
            cv2.rectangle(img, (zx1, zy1), (zx2, zy2), col, 1)
            cv2.circle(img, (tx, ty), Config.INSPECTOR_RETICLE_SIZE, col, 1)
            cv2.line(img, (tx - Config.INSPECTOR_RETICLE_LINE, ty), (tx - 5, ty), col, 1)
            cv2.line(img, (tx + 5, ty), (tx + Config.INSPECTOR_RETICLE_LINE, ty), col, 1)
            cv2.line(img, (tx, ty - Config.INSPECTOR_RETICLE_LINE), (tx, ty - 5), col, 1)
            cv2.line(img, (tx, ty + 5), (tx, ty + Config.INSPECTOR_RETICLE_LINE), col, 1)

        tag = self.snap_label if self.snap_conf <= 0 else f"{self.snap_label} {self.snap_conf:.2f}"
        footers = [
            f"X{x} Y{y} A{area}px CONF {self.track_confidence:.2f}",
            f"TAG: {tag}",
            f"{self.yolo_status}",
        ]
        for i, txt in enumerate(footers):
            yy = py2 - 42 + i * Config.HUD_LINE_HEIGHT
            c = AMBER_ACCENT if i >= 1 else col
            draw_text(img, txt, px1 + 8, yy, c, Config.HUD_FONT_SIZE_TINY)
        return img

    def draw_radar(self, img, points):
        if not self.radar_enabled:
            return img
        h, w = img.shape[:2]
        col = self.overlay_color
        now = time.time()
        r = self.radar_radius
        cx = w - r - self.radar_margin
        cy = h - r - self.radar_margin - 8
        for p in points:
            nx = (p["x"] / max(1, w)) * 2.0 - 1.0
            ny = (p["y"] / max(1, h)) * 2.0 - 1.0
            self.radar_blips.append((nx, ny, p.get("area", 1), now))
        overlay = img.copy()
        cv2.circle(overlay, (cx, cy), r + 7, self.theme["dim"], -1)
        cv2.addWeighted(overlay, Config.RADAR_OVERLAY_OPACITY, img, 1.0 - Config.RADAR_OVERLAY_OPACITY, 0, img)
        cv2.circle(img, (cx, cy), r, col, 1)
        cv2.circle(img, (cx, cy), int(r * 0.66), tuple(int(c * 0.65) for c in col), 1)
        cv2.circle(img, (cx, cy), int(r * 0.33), tuple(int(c * 0.45) for c in col), 1)
        cv2.line(img, (cx - r, cy), (cx + r, cy), tuple(int(c * 0.45) for c in col), 1)
        cv2.line(img, (cx, cy - r), (cx, cy + r), tuple(int(c * 0.45) for c in col), 1)

        self.radar_sweep_angle = (self.radar_sweep_angle + Config.RADAR_SWEEP_SPEED) % 360.0
        ang = math.radians(self.radar_sweep_angle)
        sx, sy = int(cx + math.cos(ang) * r), int(cy + math.sin(ang) * r)
        cv2.line(img, (cx, cy), (sx, sy), col, 1)

        fresh = deque(maxlen=Config.RADAR_BLIP_MAXLEN)
        strongest = 0
        for nx, ny, area, ts in self.radar_blips:
            age = now - ts
            if age <= self.radar_decay_seconds:
                fresh.append((nx, ny, area, ts))
                fade = max(0.18, 1.0 - age / self.radar_decay_seconds)
                bx = int(cx + nx * r * Config.RADAR_SCALE_FACTOR)
                by = int(cy + ny * r * Config.RADAR_SCALE_FACTOR)
                if (bx - cx) ** 2 + (by - cy) ** 2 <= r * r:
                    bcol = tuple(int(c * fade) for c in col)
                    cv2.circle(img, (bx, by), 2 if area <= Config.RADAR_AREA_SMALL_THRESHOLD else 3, bcol, -1)
                    strongest = max(strongest, int(area))
        self.radar_blips = fresh
        draw_text(img, "RADAR", cx - r, cy - r - 10, col, Config.HUD_FONT_SIZE)
        draw_text(img, f"BLIPS {len(self.radar_blips)}", cx - r, cy + r + 17, col, Config.HUD_FONT_SIZE_SMALL)
        if strongest > 0:
            draw_text(img, f"SIG {strongest}", cx + 12, cy + r + 17, col, Config.HUD_FONT_SIZE_SMALL)
        return img

    def draw_hud_text(self, img):
        h, w = img.shape[:2]
        col = self.overlay_color
        self.fps_frames += 1
        now = time.time()
        if now - self.fps_clock >= Config.FPS_SAMPLE_WINDOW:
            self.fps = self.fps_frames / (now - self.fps_clock)
            self.fps_frames = 0
            self.fps_clock = now

        target_txt = "NONE"
        if self.lock_target is not None:
            target_txt = f"X{self.lock_target['x']} Y{self.lock_target['y']} A{self.lock_target['area']}"
        snap_txt = self.snap_label if self.snap_conf <= 0 else f"{self.snap_label} {self.snap_conf:.2f}"

        lines = [
            f"GODS-EYE // {self.render_mode} | {self.theme_name}",
            f"FPS: {self.fps:.1f}  PTS: {self.last_motion_count}  THRESH: {self.motion_threshold}",
            f"LOCK: {target_txt}  CONF: {self.track_confidence:.2f}",
            self.lock_status,
            f"TAG: {snap_txt}  |  {self.yolo_status}",
        ]
        y = 28
        for line in lines:
            draw_text(img, line, Config.HUD_MARGIN, y, col, Config.HUD_FONT_SIZE)
            y += Config.HUD_LINE_HEIGHT

        warning = "GODS-EYE \u2014 CAPTURE \u2192 SNAP \u2192 KALMAN + FLOW + MEMORY"
        draw_text(img, warning, Config.HUD_MARGIN, h - 20, col, Config.HUD_FONT_SIZE_SMALL)
        return img

    # ── Main Update Loop ──────────────────────────────────────────────
    def update(self, _dt):
        with self.frame_lock:
            frame = None if self.frame is None else self.frame.copy()
        if frame is None:
            return
        frame = self.apply_camera_zoom(frame)
        display = self.render_base(frame)

        points = []
        if self.ufo_scan_enabled:
            points = self.detect_micro_motion(frame)
            self.run_yolo_snap_once(frame)
            display = self.draw_micro_motion_and_lock(display, points)
        else:
            self.prev_motion_gray = None
            self.last_motion_count = 0
            self.last_motion_area = 0

        display = self.draw_target_inspector(display, frame)
        display = self.draw_radar(display, points)
        display = self.draw_sigint_frame(display)
        display = self.draw_hud_text(display)

        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        rgb = cv2.flip(rgb, 0)
        texture = Texture.create(size=(rgb.shape[1], rgb.shape[0]), colorfmt="rgb")
        texture.blit_buffer(rgb.tobytes(), colorfmt="rgb", bufferfmt="ubyte")
        self.image.texture = texture

        platform_tag = "ANDROID" if IS_ANDROID else "DESKTOP"
        self.status.text = (
            f"GODS-EYE // {platform_tag} | pts:{self.last_motion_count} "
            f"| lock:{'ON' if self.target_locked else 'OFF'} | conf:{self.track_confidence:.2f} | tag:{self.snap_label}"
        )

    def stop(self):
        self.running = False
        try:
            if self.capture is not None:
                self.capture.release()
        except Exception:
            pass


class GodsEyeApp(App):
    def build(self):
        Window.clearcolor = (0, 0, 0, 1)
        self.root_widget = GodseyeApp()
        return self.root_widget

    def on_stop(self):
        try:
            self.root_widget.stop()
        except Exception:
            pass


if __name__ == "__main__":
    GodsEyeApp().run()
