# gods_eye_app.py
# Gods-Eye // Multi-Object Detection & Tracking System
#
# Forked from MINOS - SIGINT UFO Scanner (MIT License, Tyler Vinge 2026).
# Massively expanded with multi-object tracking, anomaly detection,
# distance estimation, sighting database, and recording.
#
# Run:
#   python gods_eye_app.py

import os
import sys
import time
import math
import random
import threading
from collections import deque
from pathlib import Path

# Ensure project root is on path
PROJECT_ROOT = str(Path(__file__).parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Setup platform paths FIRST
from gods_eye.platforms import setup_paths, platform_label, get_model_paths
IS_ANDROID = setup_paths()

import cv2
import numpy as np

from gods_eye.config import Config
from gods_eye.detector import Detector, DetectionResult
from gods_eye.tracker import MultiObjectTracker, Track
from gods_eye.anomaly import AnomalyEngine, AnomalyFlags
from gods_eye.distance import DistanceEstimator
from gods_eye.database import SightingDB
from gods_eye.recording import Recorder, SnapshotManager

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


# ── Theme Colors ──────────────────────────────────────────────────────
THEMES = {
    "GREEN":  {"primary": (0, 255, 110),   "secondary": (0, 200, 85),    "dim": (0, 45, 20)},
    "CYAN":   {"primary": (40, 220, 255),  "secondary": (30, 180, 220),  "dim": (10, 40, 50)},
    "AMBER":  {"primary": (255, 180, 40),  "secondary": (220, 150, 30),  "dim": (50, 35, 8)},
    "WHITE":  {"primary": (230, 255, 235), "secondary": (200, 230, 200),  "dim": (35, 50, 35)},
    "RED":    {"primary": (255, 50, 50),   "secondary": (220, 40, 40),   "dim": (50, 10, 10)},
}

AMBER_ACCENT = (255, 180, 40)
RED_ACCENT = (255, 50, 50)


# ── HUD Text Helper ───────────────────────────────────────────────────
def draw_text(img, text, x, y, color, font_size=0.43, shadow=True):
    if shadow:
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_size, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_size, color, 1, cv2.LINE_AA)


class GodsEyeUI(FloatLayout):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        # ── Core Engines ─────────────────────────────────────────────
        self.detector = Detector()
        self.tracker = MultiObjectTracker()
        self.anomaly_engine = AnomalyEngine()
        self.distance_estimator = DistanceEstimator()
        self.db = SightingDB()
        self.recorder = Recorder()
        self.snapshots = SnapshotManager()

        # ── Camera ───────────────────────────────────────────────────
        self.capture = None
        self.running = True
        self.frame = None
        self.frame_lock = threading.Lock()
        self.camera_index = Config.CAMERA_INDEX
        self.actual_camera_fps = Config.CAMERA_FPS

        # ── Theme ────────────────────────────────────────────────────
        self.theme_name = "GREEN"
        self.theme = THEMES["GREEN"]
        self.overlay_color = self.theme["primary"]

        self.render_mode = "NORMAL"
        self.scanline_enabled = True
        self.mirror = False
        self.camera_zoom = Config.ZOOM_DEFAULT

        # ── Micro Motion (legacy single-target) ─────────────────────
        self.ufo_scan_enabled = True
        self.motion_min_area = Config.MOTION_MIN_AREA
        self.motion_threshold = Config.MOTION_THRESHOLD
        self.motion_max_points = Config.MOTION_MAX_POINTS
        self.motion_decay_seconds = Config.MOTION_DECAY_SECONDS
        self.prev_motion_gray = None
        self.motion_history = deque(maxlen=Config.MOTION_HISTORY_MAXLEN)
        self.last_motion_count = 0
        self.last_motion_area = 0
        self.last_points = []

        # ── Focus Mode (single-target capture from reticle) ─────────
        self.capture_requested = False
        self.focus_track_id = None  # which track to focus on
        self.lock_status = "RETICLE READY"

        # ── Flow ─────────────────────────────────────────────────────
        self.flow_enabled = False  # disabled in multi-object mode
        self.flow_points = None
        self.prev_track_gray = None

        # ── Camera Controls ──────────────────────────────────────────
        self.manual_focus_enabled = False
        self.focus_value = 0
        self.focus_status = "FOCUS: AUTO"
        self.exposure_locked = False
        self.white_balance_locked = False

        # ── Radar ────────────────────────────────────────────────────
        self.radar_enabled = True
        self.radar_sweep_angle = 0.0
        self.radar_blips = deque(maxlen=Config.RADAR_BLIP_MAXLEN)
        self.radar_decay_seconds = Config.RADAR_DECAY_SECONDS
        self.radar_radius = Config.RADAR_RADIUS
        self.radar_margin = Config.RADAR_MARGIN

        # ── Detection Log ───────────────────────────────────────────
        self.recent_detections = deque(maxlen=50)  # for display

        # ── Sighting DB log filter ───────────────────────────────────
        self.log_filter_class = "ALL"
        self.log_filter_anomaly = False

        # ── FPS Tracking ────────────────────────────────────────────
        self.fps_clock = time.time()
        self.fps_frames = 0
        self.fps = 0.0
        self.detection_fps = 0.0
        self.detection_frame_count = 0

        # ── UI State ────────────────────────────────────────────────
        self.active_panel = None
        self.panel_widgets = {}
        self.show_detection_log = False

        # ── Build UI ────────────────────────────────────────────────
        self.image = Image(size_hint=(1, 1), allow_stretch=True, keep_ratio=True)
        self.add_widget(self.image)

        plat = platform_label()
        model_status = self.detector.status.split(" \u2014 ")[0] if self.detector.status else "N/A"
        self.status = Label(
            text=f"GODS-EYE // {plat} // {model_status}",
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

    # ── Panel System ─────────────────────────────────────────────────
    def _build_panel_system(self):
        self.controls_root = BoxLayout(
            orientation="vertical", size_hint=(1, None),
            height=dp(Config.PANEL_TAB_HEIGHT),
            pos_hint={"x": 0, "y": 0}, spacing=0, padding=[0, 0, 0, 0],
        )
        self.add_widget(self.controls_root)

        self.tab_bar = GridLayout(
            cols=5, size_hint=(1, None), height=dp(Config.PANEL_TAB_HEIGHT),
            spacing=dp(2), padding=[dp(4), dp(2), dp(4), dp(2)],
        )
        self.controls_root.add_widget(self.tab_bar)

        tab_defs = [
            ("DETECT", "AUTO \u2022 LOCK \u2022 FLOW"),
            ("DISPLAY", "MODE \u2022 RADAR \u2022 THEME"),
            ("CAMERA", "FOCUS \u2022 EXPOSURE \u2022 ZOOM"),
            ("TUNE", "THRESH \u2022 TRACK \u2022 KALMAN"),
            ("LOG", "SIGHTINGS \u2022 EXPORT"),
        ]
        for name, desc in tab_defs:
            btn = Button(text=name, font_size=dp(11), bold=True,
                         background_color=(0.0, 0.2, 0.1, 1), size_hint=(1, 1))
            btn.bind(on_press=self._toggle_panel)
            btn.panel_name = name
            self.tab_bar.add_widget(btn)

        self.panel_containers = {}
        for name, _ in tab_defs:
            container = BoxLayout(
                orientation="vertical", size_hint=(1, None), height=dp(0), opacity=0,
                spacing=dp(2), padding=[dp(6), dp(4), dp(6), dp(4)],
            )
            self.panel_containers[name] = container
            self.controls_root.add_widget(container)
            self.panel_widgets[name] = []

        self._build_detect_panel()
        self._build_display_panel()
        self._build_camera_panel()
        self._build_tune_panel()
        self._build_log_panel()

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
        row = GridLayout(cols=len(buttons), size_hint=(1, None),
                         height=dp(Config.PANEL_BUTTON_HEIGHT), spacing=dp(3))
        for btn in buttons:
            btn.font_size = dp(10)
            row.add_widget(btn)
        self._add_to_panel(panel_name, row)
        return row

    def _make_slider_row(self, panel_name, attr_name, label_text, min_v, max_v, value, step, callback):
        label = Label(text=label_text, size_hint=(1, None),
                      height=dp(Config.PANEL_SLIDER_HEIGHT_LABEL),
                      color=self.overlay_color, font_size=dp(10))
        slider = Slider(min=min_v, max=max_v, value=value, step=step,
                        size_hint=(1, None), height=dp(Config.PANEL_SLIDER_HEIGHT_SLIDER))
        slider.bind(value=callback)
        setattr(self, attr_name + "_label", label)
        setattr(self, attr_name + "_slider", slider)
        self._add_to_panel(panel_name, label)
        self._add_to_panel(panel_name, slider)

    # ── Panels ───────────────────────────────────────────────────────
    def _build_detect_panel(self):
        self.btn_auto_detect = ToggleButton(text="AUTO\nDETECT", state="down", font_size=dp(10))
        self.btn_auto_detect.bind(on_press=self._toggle_auto_detect)

        self.btn_capture = Button(text="FOCUS\nRETICLE", font_size=dp(10), background_color=(0.0, 0.35, 0.16, 1))
        self.btn_capture.bind(on_press=self.request_reticle_capture)

        self.btn_unlock = Button(text="UNLOCK", font_size=dp(10))
        self.btn_unlock.bind(on_press=self.unlock_target)

        self.btn_recorder = ToggleButton(text="RECORD\nOFF", state="normal", font_size=dp(10))
        self.btn_recorder.bind(on_press=self._toggle_recording)

        self.btn_snapshot = Button(text="SNAP\nSHOT", font_size=dp(10))
        self.btn_snapshot.bind(on_press=self._take_snapshot)

        self._make_button_row("DETECT", [self.btn_auto_detect, self.btn_capture, self.btn_unlock, self.btn_recorder, self.btn_snapshot])

    def _build_display_panel(self):
        self.btn_render = Button(text="MODE\nNORMAL", font_size=dp(10))
        self.btn_render.bind(on_press=self.cycle_render)

        self.btn_radar = ToggleButton(text="RADAR\nON", state="down", font_size=dp(10))
        self.btn_radar.bind(on_press=self.toggle_radar)

        self.btn_scanline = ToggleButton(text="SCAN\nLINES", state="down", font_size=dp(10))
        self.btn_scanline.bind(on_press=self.toggle_scanlines)

        self.btn_mirror = ToggleButton(text="MIRROR\nOFF", state="normal", font_size=dp(10))
        self.btn_mirror.bind(on_press=self.toggle_mirror)

        self._make_button_row("DISPLAY", [self.btn_render, self.btn_radar, self.btn_scanline, self.btn_mirror])

        self.btn_theme = Button(text="THEME\nGREEN", font_size=dp(10))
        self.btn_theme.bind(on_press=self.cycle_theme)

        self.btn_log = ToggleButton(text="DETECTION\nLOG", state="normal", font_size=dp(10))
        self.btn_log.bind(on_press=self._toggle_log_view)

        self._make_button_row("DISPLAY", [self.btn_theme, self.btn_log])

    def _build_camera_panel(self):
        self.btn_focus = ToggleButton(text="FOCUS\nAUTO", state="normal", font_size=dp(10))
        self.btn_focus.bind(on_press=self.toggle_manual_focus)

        self.btn_exp_lock = ToggleButton(text="EXP\nLOCK", state="normal", font_size=dp(10))
        self.btn_exp_lock.bind(on_press=self.toggle_exposure_lock)

        self.btn_wb_lock = ToggleButton(text="WB\nLOCK", state="normal", font_size=dp(10))
        self.btn_wb_lock.bind(on_press=self.toggle_white_balance_lock)

        self._make_button_row("CAMERA", [self.btn_focus, self.btn_exp_lock, self.btn_wb_lock])

        self._make_slider_row("CAMERA", "camera_zoom",
            f"ZOOM: {self.camera_zoom:.1f}x",
            Config.ZOOM_MIN, Config.ZOOM_MAX, self.camera_zoom, 0.1, self.on_camera_zoom)

        self._make_slider_row("CAMERA", "focus",
            "MANUAL FOCUS: AUTO",
            0, 255, self.focus_value, 1, self.on_focus)

    def _build_tune_panel(self):
        self._make_slider_row("TUNE", "threshold",
            f"SENS: {Config.YOLO_CONF_THRESHOLD:.2f}",
            0.05, 0.8, Config.YOLO_CONF_THRESHOLD, 0.01, self.on_conf_threshold)

        self._make_slider_row("TUNE", "nms_threshold",
            f"NMS: {Config.YOLO_NMS_THRESHOLD:.2f}",
            0.1, 0.8, Config.YOLO_NMS_THRESHOLD, 0.01, self.on_nms_threshold)

        self._make_slider_row("TUNE", "iou_threshold",
            f"TRACK IOU: {Config.TRACK_IOU_THRESHOLD:.2f}",
            0.1, 0.7, Config.TRACK_IOU_THRESHOLD, 0.01, self.on_iou_threshold)

        self._make_slider_row("TUNE", "kalman_process_noise",
            f"KALMAN P-NOISE: {Config.KALMAN_PROCESS_NOISE:.3f}",
            0.001, 0.1, Config.KALMAN_PROCESS_NOISE, 0.001, self.on_kalman_process_noise)

        self._make_slider_row("TUNE", "kalman_measurement_noise",
            f"KALMAN M-NOISE: {Config.KALMAN_MEASUREMENT_NOISE:.3f}",
            0.05, 2.0, Config.KALMAN_MEASUREMENT_NOISE, 0.05, self.on_kalman_measurement_noise)

        self._make_slider_row("TUNE", "anomaly_threshold",
            f"ANOMALY MIN: {Config.ANOMALY_SCORE_THRESHOLD:.2f}",
            0.1, 0.9, Config.ANOMALY_SCORE_THRESHOLD, 0.05, self.on_anomaly_threshold)

    def _build_log_panel(self):
        # Filter controls
        filter_row = GridLayout(cols=3, size_hint=(1, None), height=dp(30), spacing=dp(3))
        btn_all = Button(text="ALL CLASSES", font_size=dp(9))
        btn_all.bind(on_press=lambda _: self._set_log_filter("ALL"))
        btn_anomaly = Button(text="ANOMALOUS", font_size=dp(9))
        btn_anomaly.bind(on_press=lambda _: self._set_log_filter("ANOMALY"))
        btn_export = Button(text="EXPORT JSON", font_size=dp(9))
        btn_export.bind(on_press=lambda _: self._export_log("json"))
        filter_row.add_widget(btn_all)
        filter_row.add_widget(btn_anomaly)
        filter_row.add_widget(btn_export)
        self._add_to_panel("LOG", filter_row)

        btn_csv = Button(text="EXPORT CSV", font_size=dp(9))
        btn_csv.bind(on_press=lambda _: self._export_log("csv"))
        btn_clear = Button(text="CLEANUP OLD", font_size=dp(9))
        btn_clear.bind(on_press=lambda _: self._cleanup_db())
        btn_stats = Button(text="STATS", font_size=dp(9))
        btn_stats.bind(on_press=lambda _: self._show_db_stats())
        self._make_button_row("LOG", [btn_csv, btn_clear, btn_stats])

        # Log status label
        self.log_status_label = Label(
            text="Tap a filter to view sightings",
            size_hint=(1, None), height=dp(18),
            color=self.overlay_color, font_size=dp(10),
        )
        self._add_to_panel("LOG", self.log_status_label)

    # ── Control Handlers ─────────────────────────────────────────────
    def _toggle_auto_detect(self, *_):
        enabled = self.btn_auto_detect.state == "down"
        self.btn_auto_detect.text = "AUTO\nDETECT" if enabled else "AUTO\nOFF"
        if not enabled:
            self.tracker.reset()

    def _toggle_recording(self, *_):
        if self.btn_recorder.state == "down":
            h, w = 640, 480  # will be updated on first frame
            path = self.recorder.start(w, h)
            self.btn_recorder.text = f"RECORD\n{'ON' if path else 'FAIL'}"
        else:
            path = self.recorder.stop()
            self.btn_recorder.text = "RECORD\nOFF"

    def _take_snapshot(self, *_):
        with self.frame_lock:
            frame = None if self.frame is None else self.frame.copy()
        if frame is None:
            return
        path = self.snapshots.capture(frame)
        if path:
            self.lock_status = f"SNAPSHOT SAVED: {Path(path).name}"

    def _toggle_log_view(self, *_):
        self.show_detection_log = self.btn_log.state == "down"
        self.btn_log.text = "DETECTION\nLOG" if self.show_detection_log else "DETECTION\nHIDE"

    def _set_log_filter(self, filter_type):
        self.log_filter_class = "ALL"
        self.log_filter_anomaly = False
        if filter_type == "ANOMALY":
            self.log_filter_anomaly = True
            sightings = self.db.get_anomalous(limit=20)
            self.log_status_label.text = f"ANOMALOUS: {len(sightings)} sightings"
        else:
            sightings = self.db.get_recent(limit=20)
            self.log_status_label.text = f"RECENT: {len(sightings)} sightings | Total: {self.db.get_stats()['total_sightings']}"

    def _export_log(self, fmt):
        out_dir = Config.DATA_DIR
        ts = int(time.time())
        if fmt == "json":
            path = str(out_dir / f"gods_eye_export_{ts}.json")
            self.db.export_json(path)
            self.lock_status = f"EXPORTED JSON: {Path(path).name}"
        else:
            path = str(out_dir / f"gods_eye_export_{ts}.csv")
            self.db.export_csv(path)
            self.lock_status = f"EXPORTED CSV: {Path(path).name}"

    def _cleanup_db(self):
        self.db.cleanup_old()
        deleted = self.snapshots.cleanup_old()
        self.lock_status = f"CLEANUP: {deleted} snapshots removed"

    def _show_db_stats(self):
        stats = self.db.get_stats()
        class_str = ", ".join(f"{k}:{v}" for k, v in list(stats["by_class"].items())[:5])
        self.log_status_label.text = (
            f"Total: {stats['total_sightings']} | "
            f"Tracks: {stats['unique_tracks']} | "
            f"Anomalous: {stats['anomalous_count']} | "
            f"Classes: {class_str}"
        )

    def request_reticle_capture(self, *_):
        self.capture_requested = True
        self.lock_status = "CAPTURE ARMED: click nearest track"

    def unlock_target(self, *_):
        self.focus_track_id = None
        self.capture_requested = False
        self.lock_status = "RETICLE READY"

    def toggle_manual_focus(self, *_):
        self.manual_focus_enabled = self.btn_focus.state == "down"
        self.btn_focus.text = "FOCUS\nMAN" if self.manual_focus_enabled else "FOCUS\nAUTO"
        self._apply_focus_value()

    def toggle_exposure_lock(self, *_):
        self.exposure_locked = self.btn_exp_lock.state == "down"
        self.btn_exp_lock.text = "EXP\nLOCK" if self.exposure_locked else "EXP\nAUTO"
        self._apply_camera_locks()
        self.prev_motion_gray = None

    def toggle_white_balance_lock(self, *_):
        self.white_balance_locked = self.btn_wb_lock.state == "down"
        self.btn_wb_lock.text = "WB\nLOCK" if self.white_balance_locked else "WB\nAUTO"
        self._apply_camera_locks()
        self.prev_motion_gray = None

    def toggle_radar(self, *_):
        self.radar_enabled = self.btn_radar.state == "down"
        self.btn_radar.text = "RADAR\nON" if self.radar_enabled else "RADAR\nOFF"
        if not self.radar_enabled:
            self.radar_blips.clear()

    def toggle_scanlines(self, *_):
        self.scanline_enabled = self.btn_scanline.state == "down"

    def toggle_mirror(self, *_):
        self.mirror = self.btn_mirror.state == "down"
        self.btn_mirror.text = "MIRROR\nON" if self.mirror else "MIRROR\nOFF"
        self.prev_motion_gray = None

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

    # ── Slider Callbacks ─────────────────────────────────────────────
    def on_conf_threshold(self, _, value):
        Config.YOLO_CONF_THRESHOLD = float(value)
        self.threshold_label.text = f"SENS: {Config.YOLO_CONF_THRESHOLD:.2f}"

    def on_nms_threshold(self, _, value):
        Config.YOLO_NMS_THRESHOLD = float(value)
        self.nms_threshold_label.text = f"NMS: {Config.YOLO_NMS_THRESHOLD:.2f}"

    def on_iou_threshold(self, _, value):
        Config.TRACK_IOU_THRESHOLD = float(value)
        self.iou_threshold_label.text = f"TRACK IOU: {Config.TRACK_IOU_THRESHOLD:.2f}"

    def on_kalman_process_noise(self, _, value):
        Config.KALMAN_PROCESS_NOISE = float(value)
        self.kalman_process_noise_label.text = f"KALMAN P-NOISE: {Config.KALMAN_PROCESS_NOISE:.3f}"

    def on_kalman_measurement_noise(self, _, value):
        Config.KALMAN_MEASUREMENT_NOISE = float(value)
        self.kalman_measurement_noise_label.text = f"KALMAN M-NOISE: {Config.KALMAN_MEASUREMENT_NOISE:.3f}"

    def on_anomaly_threshold(self, _, value):
        Config.ANOMALY_SCORE_THRESHOLD = float(value)
        self.anomaly_threshold_label.text = f"ANOMALY MIN: {Config.ANOMALY_SCORE_THRESHOLD:.2f}"

    def on_focus(self, _, value):
        self.focus_value = int(value)
        if self.manual_focus_enabled:
            self._apply_focus_value()

    def on_camera_zoom(self, _, value):
        self.camera_zoom = max(Config.ZOOM_MIN, float(value))
        self.camera_zoom_label.text = f"ZOOM: {self.camera_zoom:.1f}x"

    # ── Camera ───────────────────────────────────────────────────────
    def start_camera(self):
        self.capture = cv2.VideoCapture(self.camera_index)
        try:
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, Config.CAMERA_WIDTH)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.CAMERA_HEIGHT)
            self.capture.set(cv2.CAP_PROP_FPS, Config.CAMERA_FPS)
            reported = self.capture.get(cv2.CAP_PROP_FPS)
            if reported > 0:
                self.actual_camera_fps = reported
        except Exception:
            pass

        t = threading.Thread(target=self._camera_loop, daemon=True)
        t.start()

    def _camera_loop(self):
        consecutive_failures = 0
        while self.running:
            if self.capture is None or not self.capture.isOpened():
                consecutive_failures += 1
                if consecutive_failures >= 30:
                    self._restart_camera()
                    consecutive_failures = 0
                time.sleep(Config.CAMERA_THREAD_SLEEP_OPEN)
                continue
            ok, frame = self.capture.read()
            if not ok or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= 30:
                    self._restart_camera()
                    consecutive_failures = 0
                time.sleep(Config.CAMERA_THREAD_SLEEP_FAIL)
                continue
            consecutive_failures = 0
            if self.mirror:
                frame = cv2.flip(frame, 1)
            with self.frame_lock:
                self.frame = frame
            time.sleep(Config.CAMERA_THREAD_SLEEP_SUCCESS)

    def _restart_camera(self):
        try:
            if self.capture is not None:
                self.capture.release()
        except Exception:
            pass
        try:
            self.capture = cv2.VideoCapture(self.camera_index)
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, Config.CAMERA_WIDTH)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.CAMERA_HEIGHT)
        except Exception:
            pass

    def _apply_focus_value(self):
        if self.capture is None:
            return
        try:
            if self.manual_focus_enabled:
                self.capture.set(cv2.CAP_PROP_AUTOFOCUS, 0)
                self.capture.set(cv2.CAP_PROP_FOCUS, float(self.focus_value))
                self.focus_status = f"FOCUS: MANUAL {self.focus_value}"
            else:
                self.capture.set(cv2.CAP_PROP_AUTOFOCUS, 1)
                self.focus_status = "FOCUS: AUTO"
        except Exception as exc:
            self.focus_status = f"FOCUS: DRIVER IGNORED"

    def _apply_camera_locks(self):
        if self.capture is None:
            return
        try:
            self.capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25 if self.exposure_locked else 0.75)
            self.capture.set(cv2.CAP_PROP_AUTO_WB, 0 if self.white_balance_locked else 1)
        except Exception:
            pass

    # ── Frame Processing ─────────────────────────────────────────────
    def _apply_zoom(self, frame):
        z = max(Config.ZOOM_MIN, float(self.camera_zoom))
        if z <= 1.01:
            return frame
        h, w = frame.shape[:2]
        cw, ch = max(8, int(w / z)), max(8, int(h / z))
        x1, y1 = max(0, (w - cw) // 2), max(0, (h - ch) // 2)
        crop = frame[y1:y1 + ch, x1:x1 + cw]
        if crop.size == 0:
            return frame
        return cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)

    def _render_base(self, frame):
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
            return cv2.applyColorMap(cv2.equalizeHist(gray), cv2.COLORMAP_TURBO)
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

    def _detect_micro_motion(self, frame):
        """Legacy micro-motion for visual overlay (not used for tracking in multi-object mode)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.prev_motion_gray is None:
            self.prev_motion_gray = gray
            return []

        diff = cv2.absdiff(self.prev_motion_gray, gray)
        self.prev_motion_gray = gray
        _, mask = cv2.threshold(diff, self.motion_threshold, 255, cv2.THRESH_BINARY)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        points = []
        total_area = 0
        for i in range(1, num_labels):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area >= self.motion_min_area:
                cx, cy = centroids[i]
                points.append({"x": int(cx), "y": int(cy), "area": area})
                total_area += area

        if len(points) > self.motion_max_points:
            points = random.sample(points, self.motion_max_points)

        self.last_motion_count = len(points)
        self.last_motion_area = total_area
        now = time.time()
        for p in points:
            self.motion_history.append((p["x"], p["y"], p["area"], now))
        return points

    # ── Main Pipeline ────────────────────────────────────────────────
    def _process_frame(self, frame):
        """Run detection → tracking → anomaly → distance → log."""
        h, w = frame.shape[:2]

        # Step 1: Detect
        detections = self.detector.detect(frame)

        # Step 2: Track
        if self.btn_auto_detect.state == "down":
            active_tracks = self.tracker.update(detections)
        else:
            active_tracks = self.tracker.update([])

        # Step 3: Analyze each track
        for track in active_tracks:
            # Anomaly detection
            anomaly_score, anomaly_flags = self.anomaly_engine.analyze(
                track, frame_fps=self.actual_camera_fps, frame_w=w, frame_h=h,
            )

            # Distance estimation
            est_distance = self.distance_estimator.estimate_distance(
                track.class_label, track.bbox, w, track.max_confidence, track.track_id,
            )
            est_speed = self.distance_estimator.estimate_speed(track, self.actual_camera_fps, est_distance)

            # Log to database (throttled: every N frames)
            if track.frame_count % 5 == 0:
                sid = self.db.add_sighting(
                    class_label=track.class_label,
                    confidence=track.max_confidence,
                    bbox=track.bbox,
                    center=track.center,
                    track_id=track.track_id,
                    velocity=track.velocity,
                    speed=track.speed,
                    estimated_distance=est_distance,
                    estimated_size=self.distance_estimator.estimate_size(est_distance, track.bbox, w),
                    anomaly_score=anomaly_score,
                    anomaly_flags=anomaly_flags,
                    camera_index=self.camera_index,
                )
                self.db.update_track(track.track_id, sid)

            # Store analysis results on track for rendering
            track._anomaly_score = anomaly_score
            track._anomaly_flags = anomaly_flags
            track._est_distance = est_distance
            track._est_speed = est_speed

        # Handle focus/reticle capture
        if self.capture_requested:
            focus = self.tracker.get_focus_target()
            if focus:
                self.focus_track_id = focus.track_id
                self.capture_requested = False
                self.lock_status = f"FOCUSED: #{focus.track_id} {focus.class_label}"

        # Recording
        if self.recorder.recording:
            self.recorder.write_frame(frame)

        return active_tracks

    # ── Drawing ──────────────────────────────────────────────────────
    def _draw_tracks(self, img, tracks):
        h, w = img.shape[:2]
        col = self.overlay_color

        for track in tracks:
            # Get color for class
            class_color = Config.CLASS_COLORS.get(track.class_label, col)
            x1, y1, bw, bh = track.bbox

            # Bounding box
            cv2.rectangle(img, (x1, y1), (x1 + bw, y1 + bh), class_color, 2)

            # Track ID label
            label = f"#{track.track_id} {track.class_label.upper()} {track.max_confidence:.2f}"

            # Anomaly highlight
            if hasattr(track, '_anomaly_score') and track._anomaly_score > Config.ANOMALY_SCORE_THRESHOLD:
                cv2.rectangle(img, (x1, y1), (x1 + bw, y1 + bh), RED_ACCENT, 3)
                label += f" [ANOMALY {track._anomaly_score:.2f}]"
                if hasattr(track, '_anomaly_flags') and track._anomaly_flags:
                    label += " " + ",".join(track._anomaly_flags[:2])

            # Distance/speed info
            if hasattr(track, '_est_distance') and track._est_distance:
                dist_str = self.distance_estimator.classify_distance_range(track._est_distance)
                speed_str = self.distance_estimator.classify_speed_range(track._est_speed)
                label += f" | {dist_str} ({track._est_distance:.0f}m)"
                label += f" | {speed_str} ({track._est_speed:.1f}m/s)"

            # Draw label
            draw_text(img, label, x1, max(16, y1 - 8), class_color, Config.HUD_FONT_SIZE_SMALL)

            # Center crosshair
            cx, cy = int(track.center[0]), int(track.center[1])
            cv2.circle(img, (cx, cy), 4, class_color, 1)

            # Velocity vector
            if hasattr(track, 'velocity'):
                vx, vy = track.velocity
                scale = Config.PREDICTION_VEC_SCALE
                cv2.line(img, (cx, cy), (cx + int(vx * scale), cy + int(vy * scale)),
                         AMBER_ACCENT, 1)

            # Trajectory trail
            if len(track.history) > 2:
                hist = list(track.history)[-30:]
                for i in range(1, len(hist)):
                    _, x0, y0, _ = hist[i - 1]
                    _, x1, y1, _ = hist[i]
                    alpha = i / len(hist)
                    trail_color = tuple(int(c * alpha) for c in class_color)
                    cv2.line(img, (int(x0), int(y0)), (int(x1), int(y1)), trail_color, 1)

            # Focus highlight
            if self.focus_track_id == track.track_id:
                fx1, fy1 = x1 - 5, y1 - 5
                fx2, fy2 = x1 + bw + 5, y1 + bh + 5
                cv2.rectangle(img, (fx1, fy1), (fx2, fy2), AMBER_ACCENT, 2)

        return img

    def _draw_frame_overlay(self, img):
        h, w = img.shape[:2]
        col = self.overlay_color
        margin = Config.HUD_MARGIN_FRAME
        blen = Config.HUD_CORNER_BRACKET_LENGTH

        # Corner brackets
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

        # Center reticle
        cx, cy = w // 2, h // 2
        ret_col = AMBER_ACCENT if self.capture_requested else col
        for p1, p2 in [
            ((cx - Config.RETICLE_OUTER, cy), (cx - Config.RETICLE_INNER, cy)),
            ((cx + Config.RETICLE_INNER, cy), (cx + Config.RETICLE_OUTER, cy)),
            ((cx, cy - Config.RETICLE_OUTER), (cx, cy - Config.RETICLE_INNER)),
            ((cx, cy + Config.RETICLE_INNER), (cx, cy + Config.RETICLE_OUTER)),
        ]:
            cv2.line(img, p1, p2, ret_col, 1)
        cv2.circle(img, (cx, cy), Config.RETICLE_CIRCLE, ret_col, 1)

        # Scanlines
        if self.scanline_enabled:
            for y in range(0, h, Config.MOTION_SCANLINE_INTERVAL):
                cv2.line(img, (0, y), (w, y), self.theme["dim"], 1)

        return img

    def _draw_hud(self, img):
        h, w = img.shape[:2]
        col = self.overlay_color

        # FPS calc
        self.fps_frames += 1
        now = time.time()
        if now - self.fps_clock >= Config.FPS_SAMPLE_WINDOW:
            self.fps = self.fps_frames / (now - self.fps_clock)
            self.fps_frames = 0
            self.fps_clock = now

        track_count = self.tracker.active_count
        model_name = self.detector.status.split(" \u2014 ")[0] if self.detector.status else "N/A"

        lines = [
            f"GODS-EYE // {self.render_mode} | {self.theme_name}",
            f"FPS: {self.fps:.1f}  TRACKS: {track_count}  MODEL: {model_name}",
            f"DETECTOR: {self.detector.status}",
        ]

        if self.recorder.recording:
            lines.append(f"RECORDING: {self.recorder.elapsed_str}")

        if self.focus_track_id is not None:
            t = self.tracker.get_track_by_id(self.focus_track_id)
            if t:
                lines.append(f"FOCUS: #{t.track_id} {t.class_label} conf={t.max_confidence:.2f}")

        lines.append(self.lock_status)

        y = 28
        for line in lines:
            draw_text(img, line, Config.HUD_MARGIN, y, col, Config.HUD_FONT_SIZE)
            y += Config.HUD_LINE_HEIGHT

        # Bottom bar
        bottom = f"TRACKS: {track_count} | {platform_label()}"
        if track_count > 0:
            class_counts = {}
            for t in self.tracker.active_tracks:
                class_counts[t.class_label] = class_counts.get(t.class_label, 0) + 1
            bottom += " | " + " ".join(f"{k}:{v}" for k, v in class_counts.items())
        draw_text(img, bottom, Config.HUD_MARGIN, h - 20, col, Config.HUD_FONT_SIZE_SMALL)

        # Detection log overlay
        if self.show_detection_log and self.recent_detections:
            self._draw_detection_log_overlay(img)

        return img

    def _draw_detection_log_overlay(self, img):
        """Show recent detections as a small overlay panel."""
        h, w = img.shape[:2]
        panel_w, panel_h = 260, min(200, h // 3)
        px1, py1 = Config.HUD_MARGIN, h // 2 - panel_h // 2
        px2, py2 = px1 + panel_w, py1 + panel_h

        # Background
        overlay = img.copy()
        cv2.rectangle(overlay, (px1, py1), (px2, py2), self.theme["dim"], -1)
        cv2.addWeighted(overlay, 0.8, img, 0.2, 0, img)
        cv2.rectangle(img, (px1, py1), (px2, py2), self.overlay_color, 1)

        draw_text(img, "DETECTION LOG", px1 + 6, py1 + 16, self.overlay_color, Config.HUD_FONT_SIZE_SMALL)

        # Show recent sightings from DB
        if self.log_filter_anomaly:
            sightings = self.db.get_anomalous(limit=8)
        else:
            sightings = self.db.get_recent(limit=8)

        y = py1 + 32
        for s in sightings[:8]:
            time_str = s.get("datetime_iso", "?")[11:19]
            cls = s.get("class_label", "?")
            conf = s.get("confidence", 0)
            anomaly = s.get("anomaly_score", 0)
            line = f"{time_str} {cls:12s} {conf:.2f}"
            if anomaly > Config.ANOMALY_SCORE_THRESHOLD:
                line += f" [A:{anomaly:.2f}]"
            color = RED_ACCENT if anomaly > Config.ANOMALY_SCORE_THRESHOLD else self.overlay_color
            draw_text(img, line, px1 + 6, y, color, Config.HUD_FONT_SIZE_TINY)
            y += 14
            if y > py2 - 10:
                break

    def _draw_radar(self, img, tracks):
        if not self.radar_enabled:
            return img
        h, w = img.shape[:2]
        col = self.overlay_color
        now = time.time()
        r = self.radar_radius
        rcx = w - r - self.radar_margin
        rcy = h - r - self.radar_margin - 8

        # Add track blips
        for track in tracks:
            nx = (track.center[0] / max(1, w)) * 2.0 - 1.0
            ny = (track.center[1] / max(1, h)) * 2.0 - 1.0
            area = track.bbox[2] * track.bbox[3]
            self.radar_blips.append((nx, ny, area, now, track.track_id, track.class_label))

        # Background circle
        overlay = img.copy()
        cv2.circle(overlay, (rcx, rcy), r + 7, self.theme["dim"], -1)
        cv2.addWeighted(overlay, Config.RADAR_OVERLAY_OPACITY, img, 1.0 - Config.RADAR_OVERLAY_OPACITY, 0, img)

        # Radar rings
        cv2.circle(img, (rcx, rcy), r, col, 1)
        cv2.circle(img, (rcx, rcy), int(r * 0.66), tuple(int(c * 0.65) for c in col), 1)
        cv2.circle(img, (rcx, rcy), int(r * 0.33), tuple(int(c * 0.45) for c in col), 1)
        cv2.line(img, (rcx - r, rcy), (rcx + r, rcy), tuple(int(c * 0.45) for c in col), 1)
        cv2.line(img, (rcx, rcy - r), (rcx, rcy + r), tuple(int(c * 0.45) for c in col), 1)

        # Sweep
        self.radar_sweep_angle = (self.radar_sweep_angle + Config.RADAR_SWEEP_SPEED) % 360.0
        ang = math.radians(self.radar_sweep_angle)
        sx, sy = int(rcx + math.cos(ang) * r), int(rcy + math.sin(ang) * r)
        cv2.line(img, (rcx, rcy), (sx, sy), col, 1)

        # Blips
        fresh = deque(maxlen=Config.RADAR_BLIP_MAXLEN)
        for nx, ny, area, ts, tid, cls in self.radar_blips:
            age = now - ts
            if age <= self.radar_decay_seconds:
                fresh.append((nx, ny, area, ts, tid, cls))
                fade = max(0.18, 1.0 - age / self.radar_decay_seconds)
                bx = int(rcx + nx * r * Config.RADAR_SCALE_FACTOR)
                by = int(rcy + ny * r * Config.RADAR_SCALE_FACTOR)
                if (bx - rcx) ** 2 + (by - rcy) ** 2 <= r * r:
                    bcol = tuple(int(c * fade) for c in col)
                    cv2.circle(img, (bx, by), 3, bcol, -1)
                    # Label
                    draw_text(img, f"#{tid}", bx + 5, by, bcol, 0.2)
        self.radar_blips = fresh

        draw_text(img, "RADAR", rcx - r, rcy - r - 10, col, Config.HUD_FONT_SIZE)
        draw_text(img, f"TRACKS: {len(tracks)}", rcx - r, rcy + r + 17, col, Config.HUD_FONT_SIZE_SMALL)
        return img

    # ── Update Loop ──────────────────────────────────────────────────
    def update(self, _dt):
        with self.frame_lock:
            frame = None if self.frame is None else self.frame.copy()
        if frame is None:
            return

        frame = self._apply_zoom(frame)
        display = self._render_base(frame)

        # Process pipeline
        tracks = self._process_frame(frame)

        # Also do legacy micro-motion for visual effect
        points = []
        if self.ufo_scan_enabled:
            points = self._detect_micro_motion(frame)

        # Draw overlays
        display = self._draw_tracks(display, tracks)
        display = self._draw_micro_motion_points(display, points)
        display = self._draw_radar(display, tracks)
        display = self._draw_frame_overlay(display)
        display = self._draw_hud(display)

        # Show to screen
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        rgb = cv2.flip(rgb, 0)
        texture = Texture.create(size=(rgb.shape[1], rgb.shape[0]), colorfmt="rgb")
        texture.blit_buffer(rgb.tobytes(), colorfmt="rgb", bufferfmt="ubyte")
        self.image.texture = texture

        # Status bar
        plat = platform_label()
        self.status.text = (
            f"GODS-EYE // {plat} | tracks:{self.tracker.active_count} "
            f"| {self.detector.status[:30]}"
        )

    def _draw_micro_motion_points(self, img, points):
        """Draw legacy micro-motion dots."""
        if not points:
            return img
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
        return img

    def stop(self):
        self.running = False
        if self.recorder.recording:
            self.recorder.stop()
        try:
            if self.capture is not None:
                self.capture.release()
        except Exception:
            pass
        try:
            self.db.close()
        except Exception:
            pass


def request_android_permissions():
    if not IS_ANDROID:
        return
    try:
        from android.permissions import request_permissions, Permission
        request_permissions([Permission.CAMERA])
    except Exception:
        pass


class GodsEyeApp(App):
    def build(self):
        Window.clearcolor = (0, 0, 0, 1)
        self.root_widget = GodsEyeUI()
        return self.root_widget

    def on_stop(self):
        try:
            self.root_widget.stop()
        except Exception:
            pass


def main_cli():
    """CLI entry point for gods-eye command."""
    import argparse
    parser = argparse.ArgumentParser(description="Gods-Eye — Multi-Object Detection System")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--model", type=str, help="Path to YOLO ONNX model")
    parser.add_argument("--no-ui", action="store_true", help="Headless mode (detection only)")
    parser.add_argument("--export-db", type=str, help="Export database to JSON file")
    args = parser.parse_args()

    if args.export_db:
        from gods_eye.database import SightingDB
        db = SightingDB()
        db.export_json(args.export_db)
        print(f"Exported to {args.export_db}")
        return

    Config.CAMERA_INDEX = args.camera
    if args.model:
        Config.MODEL_DIR = Path(args.model).parent

    if args.no_ui:
        print("Headless mode — running detection pipeline...")
        _run_headless()
    else:
        GodsEyeApp().run()


def _run_headless():
    """Run detection without GUI (for server/headless use)."""
    import signal
    running = [True]

    def handle_signal(sig, frame):
        running[0] = False

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    cap = cv2.VideoCapture(Config.CAMERA_INDEX)
    detector = Detector()
    tracker = MultiObjectTracker()
    anomaly = AnomalyEngine()
    db = SightingDB()

    print(f"Camera {Config.CAMERA_INDEX} — {detector.status}")
    print("Press Ctrl+C to stop.")

    frame_num = 0
    while running[0]:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.1)
            continue

        dets = detector.detect(frame)
        tracks = tracker.update(dets)

        for track in tracks:
            score, flags = anomaly.analyze(track, 30, frame.shape[1], frame.shape[0])
            if track.frame_count % 10 == 0:
                sid = db.add_sighting(
                    class_label=track.class_label,
                    confidence=track.max_confidence,
                    bbox=track.bbox,
                    center=track.center,
                    track_id=track.track_id,
                    velocity=track.velocity,
                    speed=track.speed,
                    anomaly_score=score,
                    anomaly_flags=flags,
                )
                db.update_track(track.track_id, sid)

        frame_num += 1
        if frame_num % 30 == 0:
            print(f"Frame {frame_num} | Tracks: {len(tracks)}")
        time.sleep(0.03)

    cap.release()
    db.close()
    print("Stopped.")


if __name__ == "__main__":
    main_cli()
