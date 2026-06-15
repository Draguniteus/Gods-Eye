"""
alerts.py — Gods-Eye Alert/Notification System

Triggers alerts on anomalous or security-relevant detections.
- Sound alarm (beep/wav file)
- Android vibration
- Visual flash on screen
- Configurable rules and cooldowns
"""

import time
import threading
from typing import Optional

from gods_eye.config import Config


class AlertConfig:
    """Alert trigger rules."""
    # Which anomaly flags trigger alerts
    ALERT_FLAGS = {
        "fast_approach",
        "impossible_accel",
        "security_relevant",
        "hovering",
    }

    # Minimum anomaly score to trigger
    MIN_SCORE = 0.4

    # Which class labels always trigger (regardless of anomaly)
    ALWAYS_ALERT_CLASSES = {"drone", "ufo", "helicopter"}

    # Cooldown between alerts (seconds)
    COOLDOWN = 10.0

    # Alert sound volume (0.0-1.0)
    VOLUME = 0.7

    # Alert duration (seconds)
    DURATION = 2.0


class AlertSystem:
    """Manages alert triggering with cooldown and multi-modal output."""

    def __init__(self):
        self.last_alert_time = 0.0
        self.active = True
        self.alert_count = 0
        self._flash_state = False
        self._flash_end_time = 0.0
        self._alert_thread = None

    def check_and_alert(
        self,
        class_label: str,
        anomaly_score: float,
        anomaly_flags: list,
        confidence: float,
    ) -> bool:
        """
        Check if a detection should trigger an alert.
        Returns True if alert was triggered.
        """
        if not self.active:
            return False

        # Cooldown check
        now = time.time()
        if now - self.last_alert_time < AlertConfig.COOLDOWN:
            return False

        # Check conditions
        should_alert = False
        reason = ""

        # Always alert for specific classes
        if class_label in AlertConfig.ALWAYS_ALERT_CLASSES:
            should_alert = True
            reason = f"ALERT CLASS: {class_label}"

        # Check anomaly flags
        if anomaly_score >= AlertConfig.MIN_SCORE:
            matching = set(anomaly_flags) & AlertConfig.ALERT_FLAGS
            if matching:
                should_alert = True
                reason = f"ANOMALY {anomaly_score:.2f}: {','.join(matching)}"

        if not should_alert:
            return False

        self.last_alert_time = now
        self.alert_count += 1
        self._trigger_alert(reason)
        return True

    def _trigger_alert(self, reason: str):
        """Fire all alert modalities."""
        # Visual flash
        self._flash_state = True
        self._flash_end_time = time.time() + AlertConfig.DURATION

        # Sound (in thread to not block)
        if self._alert_thread is None or not self._alert_thread.is_alive():
            self._alert_thread = threading.Thread(
                target=self._play_alert_sound, daemon=True
            )
            self._alert_thread.start()

        # Vibration (Android)
        self._vibrate()

    def _play_alert_sound(self):
        """Play alert sound."""
        try:
            # Try Android media player first
            try:
                from jnius import autoclass
                MediaPlayer = autoclass('android.media.MediaPlayer')
                AudioManager = autoclass('android.media.AudioManager')
                RingtoneManager = autoclass('android.media.RingtoneManager')

                uri = RingtoneManager.getDefaultUri(RingtoneManager.TYPE_NOTIFICATION)
                mp = MediaPlayer.create(None, uri)  # type: ignore
                mp.start()
                return
            except Exception:
                pass

            # Fallback: generate beep with simple audio
            try:
                import winsound  # Windows only
                winsound.Beep(800, 500)
                winsound.Beep(1000, 300)
            except Exception:
                # Linux/macOS: try system beep
                import os
                os.system('printf "\a"')
        except Exception:
            pass

    def _vibrate(self):
        """Vibrate device (Android only)."""
        try:
            from jnius import autoclass
            Vibrator = autoclass('android.os.Vibrator')
            Context = autoclass('android.content.Context')
            from android import mActivity

            vibrator = mActivity.getSystemService(Context.VIBRATOR_SERVICE)
            if vibrator.hasVibrator():
                # Vibrate for 200ms
                vibrator.vibrate(200)
        except Exception:
            pass

    @property
    def is_flashing(self) -> bool:
        """Check if visual flash is currently active."""
        now = time.time()
        if self._flash_state and now >= self._flash_end_time:
            self._flash_state = False
        return self._flash_state

    def reset(self):
        """Reset alert counter."""
        self.alert_count = 0

    @property
    def status_text(self) -> str:
        """Alert system status."""
        if not self.active:
            return "ALERTS: OFF"
        if self.is_flashing:
            return "ALERT: TRIGGERED!"
        return f"ALERTS: ON ({self.alert_count} fired)"
