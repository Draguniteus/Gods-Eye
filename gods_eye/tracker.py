"""
tracker.py — Gods-Eye Multi-Object Tracker

Implements a SORT/ByteTrack-style tracker that maintains unique IDs across frames
for all detected objects. Handles track creation, association, prediction, and loss.
"""

import math
from collections import deque
from typing import Optional

import numpy as np

from gods_eye.config import Config


class Track:
    """Represents a tracked object across frames."""

    _next_id = 1

    def __init__(self, detection: "DetectionResult", frame_num: int):
        self.track_id = Track._next_id
        Track._next_id += 1

        self.class_label = detection.class_label
        self.class_id = detection.class_id
        self.max_confidence = detection.confidence
        self.frame_count = 1
        self.first_seen_frame = frame_num
        self.last_seen_frame = frame_num

        # State: [x, y, w, h, vx, vy]
        cx, cy = detection.center
        self.state = np.array([
            float(cx), float(cy),
            float(detection.bbox[2]), float(detection.bbox[3]),
            0.0, 0.0  # velocity
        ], dtype=np.float32)

        # History
        self.history: deque[tuple] = deque(maxlen=300)
        self.history.append((frame_num, cx, cy, detection.confidence))

        # Status
        self.is_confirmed = False
        self.is_lost = False
        self.lost_since_frame = 0
        self.consecutive_misses = 0

        # Kalman filter
        self.kf = self._create_kalman()

    @classmethod
    def reset_ids(cls):
        Track._next_id = 1

    def _create_kalman(self):
        k = np.zeros((6, 6), dtype=np.float32)
        # State: x, y, w, h, vx, vy
        # Transition matrix
        F = np.eye(6, dtype=np.float32)
        F[0, 4] = 1.0  # x += vx
        F[1, 5] = 1.0  # y += vy
        # Measurement matrix (observe x, y, w, h)
        H = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
        ], dtype=np.float32)
        return {"F": F, "H": H, "P": np.eye(6, dtype=np.float32),
                "Q": np.eye(6, dtype=np.float32) * Config.KALMAN_PROCESS_NOISE,
                "R": np.eye(4, dtype=np.float32) * Config.KALMAN_MEASUREMENT_NOISE}

    def predict(self):
        """Predict next state using Kalman filter."""
        F = self.kf["F"]
        Q = self.kf["Q"]
        P = self.kf["P"]

        # State prediction
        self.state = F @ self.state
        # Covariance prediction
        self.kf["P"] = F @ P @ F.T + Q

        return (self.state[0], self.state[1])

    def update(self, detection: "DetectionResult", frame_num: int):
        """Update track state with a new detection."""
        H = self.kf["H"]
        R = self.kf["R"]
        P = self.kf["P"]

        # Measurement: [cx, cy, w, h]
        z = np.array([
            detection.center[0], detection.center[1],
            detection.bbox[2], detection.bbox[3]
        ], dtype=np.float32)

        # Kalman gain
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)

        # Innovation
        y = z - (H @ self.state)

        # Update state
        self.state = self.state + K @ y
        # Update covariance
        I6 = np.eye(6, dtype=np.float32)
        self.kf["P"] = (I6 - K @ H) @ P

        # Update velocity estimate
        self.max_confidence = max(self.max_confidence, detection.confidence)
        self.frame_count += 1
        self.last_seen_frame = frame_num
        self.consecutive_misses = 0
        self.is_lost = False

        self.history.append((frame_num, self.state[0], self.state[1], detection.confidence))

        if not self.is_confirmed and self.frame_count >= Config.TRACK_MIN_HITS:
            self.is_confirmed = True

    @property
    def velocity(self) -> tuple:
        """Current velocity estimate (vx, vy)."""
        return (float(self.state[4]), float(self.state[5]))

    @property
    def speed(self) -> float:
        """Current speed magnitude."""
        return math.hypot(self.state[4], self.state[5])

    @property
    def center(self) -> tuple:
        return (float(self.state[0]), float(self.state[1]))

    @property
    def bbox(self) -> tuple:
        """Predicted bounding box (x, y, w, h)."""
        cx, cy, w, h = self.state[:4]
        return (int(cx - w / 2), int(cy - h / 2), int(max(1, w)), int(max(1, h)))

    def iou_with(self, detection: "DetectionResult") -> float:
        """Compute IoU between predicted bbox and detection bbox."""
        px1, py1, pw, ph = self.bbox
        dx1, dy1, dw, dh = detection.bbox

        px2, py2 = px1 + pw, py1 + ph
        dx2, dy2 = dx1 + dw, dy1 + dh

        ix1 = max(px1, dx1)
        iy1 = max(py1, dy1)
        ix2 = min(px2, dx2)
        iy2 = min(py2, dy2)

        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = pw * ph + dw * dh - inter

        return inter / union if union > 0 else 0.0

    def distance_to(self, detection: "DetectionResult") -> float:
        """Euclidean distance from predicted center to detection center."""
        return math.hypot(
            self.state[0] - detection.center[0],
            self.state[1] - detection.center[1],
        )


class MultiObjectTracker:
    """SORT-style multi-object tracker."""

    def __init__(self):
        self.tracks: list[Track] = []
        self.active_tracks: list[Track] = []
        self.lost_tracks: list[Track] = []
        self.frame_num = 0
        self.total_tracks_ever = 0

    def update(self, detections: list["DetectionResult"]) -> list[Track]:
        """
        Process detections for a new frame.
        Returns list of active tracks.
        """
        self.frame_num += 1

        if not detections:
            # No detections — predict all tracks, increment misses
            self._predict_all()
            return self._collect_active()

        # Step 1: Predict all existing tracks
        self._predict_all()

        # Step 2: Associate detections to tracks (high confidence)
        high_conf = [d for d in detections if d.confidence >= Config.TRACK_CONF_HIGH]
        low_conf = [d for d in detections if d.confidence < Config.TRACK_CONF_HIGH]

        active = [t for t in self.tracks if not t.is_lost]

        # Match high-confidence detections
        matched_tracks, matched_dets, unmatched_tracks, unmatched_dets = \
            self._associate_detections(active, high_conf)

        # Match low-confidence detections to unmatched tracks (ByteTrack second pass)
        _, _, _, remaining_unmatched_dets = \
            self._associate_detections(
                [t for t in unmatched_tracks],
                low_conf,
                threshold=Config.TRACK_LOW_IOU_THRESHOLD,
            )

        # Update matched tracks
        for track, det in zip(matched_tracks, matched_dets):
            track.update(det, self.frame_num)

        # Update low-conf matched tracks
        for track_idx, det_idx in zip(
            [i for i, t in enumerate(unmatched_tracks) if t in matched_tracks],
            range(len([d for d in low_conf if d in matched_dets]))
        ):
            pass  # Already handled above

        # Create new tracks for unmatched detections
        for det in unmatched_dets + remaining_unmatched_dets:
            if det.confidence >= Config.TRACK_CONF_LOW:
                track = Track(det, self.frame_num)
                self.tracks.append(track)
                self.total_tracks_ever += 1

        # Mark unmatched tracks as lost
        for track in unmatched_tracks:
            if track not in matched_tracks:
                track.consecutive_misses += 1
                if track.consecutive_misses > Config.TRACK_MAX_LOST:
                    track.is_lost = True

        return self._collect_active()

    def _predict_all(self):
        """Predict next state for all non-lost tracks."""
        for track in self.tracks:
            if not track.is_lost:
                track.predict()
                track.consecutive_misses += 1

    def _associate_detections(
        self, tracks: list[Track], detections: list["DetectionResult"],
        threshold: float = None,
    ) -> tuple:
        """Associate detections to tracks using IoU matching (greedy)."""
        threshold = threshold or Config.TRACK_IOU_THRESHOLD

        matched_tracks = []
        matched_dets = []
        unmatched_tracks = list(tracks)
        unmatched_dets = list(detections)

        if not tracks or not detections:
            return matched_tracks, matched_dets, unmatched_tracks, unmatched_dets

        # Build cost matrix (1 - IoU)
        cost_matrix = []
        for track in tracks:
            row = []
            for det in detections:
                iou = track.iou_with(det)
                row.append(1.0 - iou)
            cost_matrix.append(row)

        cost_matrix = np.array(cost_matrix, dtype=np.float32)

        # Greedy matching (simple, no Hungarian needed for small counts)
        used_tracks = set()
        used_dets = set()

        while True:
            if cost_matrix.size == 0:
                break
            min_val = cost_matrix.min()
            if min_val > (1.0 - threshold):
                break

            min_pos = np.unravel_index(cost_matrix.argmin(), cost_matrix.shape)
            track_idx, det_idx = min_pos

            # Map back to original indices
            orig_track_idx = list(range(len(tracks)))[track_idx]
            orig_det_idx = list(range(len(detections)))[det_idx]

            if orig_track_idx not in used_tracks and orig_det_idx not in used_dets:
                matched_tracks.append(tracks[orig_track_idx])
                matched_dets.append(detections[orig_det_idx])
                used_tracks.add(orig_track_idx)
                used_dets.add(orig_det_idx)

            # Remove from consideration
            cost_matrix[track_idx, :] = 2.0
            cost_matrix[:, det_idx] = 2.0

            if np.all(cost_matrix > 1.9):
                break

        unmatched_tracks = [t for t in tracks if t not in matched_tracks]
        unmatched_dets = [d for d in detections if d not in matched_dets]

        return matched_tracks, matched_dets, unmatched_tracks, unmatched_dets

    def _collect_active(self) -> list[Track]:
        """Collect all non-lost, confirmed tracks."""
        self.active_tracks = [
            t for t in self.tracks
            if not t.is_lost and (t.is_confirmed or t.frame_count >= Config.TRACK_MIN_HITS - 1)
        ]
        return self.active_tracks

    def get_track_by_id(self, track_id: int) -> Optional[Track]:
        for t in self.tracks:
            if t.track_id == track_id:
                return t
        return None

    def get_focus_target(self, track_id: Optional[int] = None) -> Optional[Track]:
        """Get the track to focus on (single-target inspector mode)."""
        if track_id:
            t = self.get_track_by_id(track_id)
            return t if t and not t.is_lost else None
        # Return highest-confidence active track
        if self.active_tracks:
            return max(self.active_tracks, key=lambda t: t.max_confidence)
        return None

    @property
    def active_count(self) -> int:
        return len(self.active_tracks)

    def reset(self):
        self.tracks.clear()
        self.active_tracks.clear()
        self.lost_tracks.clear()
        self.frame_num = 0
        self.total_tracks_ever = 0
        Track.reset_ids()
