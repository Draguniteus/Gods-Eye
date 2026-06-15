"""
detector.py — Gods-Eye Object Detection Engine

Supports:
1. Custom Gods-Eye model (28 classes: COCO subset + aerial/surveillance)
2. Standard YOLOv8 COCO model (80 classes) with class mapping
3. Heuristic fallback classifier for unknown objects

Auto-selects the best available model at startup.
"""

import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from gods_eye.config import Config
from gods_eye.platforms import get_model_paths


class DetectionResult:
    """Single detection result."""
    __slots__ = ("class_id", "class_label", "confidence", "bbox", "center", "area")

    def __init__(self, class_id: int, class_label: str, confidence: float,
                 bbox: tuple, center: tuple, area: int):
        self.class_id = class_id
        self.class_label = class_label
        self.confidence = confidence
        self.bbox = bbox        # (x, y, w, h)
        self.center = center    # (cx, cy)
        self.area = area        # w * h

    def to_dict(self) -> dict:
        return {
            "class_id": self.class_id,
            "class_label": self.class_label,
            "confidence": self.confidence,
            "bbox": self.bbox,
            "center": self.center,
            "area": self.area,
        }


# ── COCO to Gods-Eye Class Mapping ───────────────────────────────────
# Maps COCO class indices to Gods-Eye class indices
# COCO has 80 classes, Gods-Eye uses 28 (subset + extended)
COCO_TO_GODSEYE = {
    # COCO idx → Gods-Eye class name
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "airplane",
    5: "bus",
    6: "train",
    7: "truck",
    8: "boat",
    14: "bird",      # COCO bird → Gods-Eye bird
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    15: "cat",
    24: "backpack",
    25: "umbrella",
    26: "handbag",
    # Unmapped COCO classes → "unknown"
}

# Standard COCO class names (for reference)
COCO_NAMES = [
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


class HeuristicClassifier:
    """
    Fallback classifier for objects not in COCO.
    Uses simple heuristics based on bounding box properties:
    - Aspect ratio, size, position in frame
    - Motion patterns (if available)
    """

    @staticmethod
    def classify(bbox: tuple, frame_h: int, conf: float) -> str:
        """
        Guess what an unknown object might be based on its bbox.
        Returns a class label from Gods-Eye classes.
        """
        x, y, w, h = bbox

        # Position-based hints
        height_ratio = y / max(1, frame_h)  # 0=top, 1=bottom
        aspect = w / max(1, h)
        area = w * h

        # Heuristic rules
        # Small objects high in frame → likely aerial
        if height_ratio < 0.3 and area < 500:
            if aspect > 2.0:
                return "airplane"  # Long and thin, high up
            elif aspect < 0.5:
                return "balloon"  # Tall and narrow
            else:
                return "drone"  # Small square-ish object in sky

        # Medium objects high in frame
        if height_ratio < 0.4 and 500 < area < 5000:
            if aspect > 3.0:
                return "airplane"  # Very elongated
            elif 0.8 < aspect < 1.5:
                return "helicopter"  # Roughly square
            else:
                return "kite"

        # Large objects
        if area > 10000:
            if height_ratio > 0.6:
                return "truck"  # Large, near bottom (on ground)
            else:
                return "bus"

        # Default
        return "unknown"


class Detector:
    """YOLO ONNX object detector with multi-model support."""

    def __init__(self):
        self.net = None
        self.loaded = False
        self.model_path = None
        self.model_type = "none"  # "custom", "coco", or "none"
        self.status = "INITIALIZING"
        self.num_classes = 0
        self.class_names = []
        self.heuristic = HeuristicClassifier()
        self._load_best_model()

    def _find_model(self) -> Optional[tuple]:
        """
        Find the best available model.
        Returns (path, type, num_classes) or None.
        Priority: Custom Gods-Eye > COCO YOLO > Nothing
        """
        paths = get_model_paths()

        # 1. Try custom Gods-Eye model first
        custom_path = Config.MODEL_DIR / "gods_eye_v1.onnx"
        if custom_path.exists() and custom_path.stat().st_size > 1024 * 1024:
            return (str(custom_path), "custom", Config.NUM_CLASSES if hasattr(Config, 'NUM_CLASSES') else 28)

        # 2. Try standard YOLOv8 models
        for key in ("yolo_onnx", "yolo_onnx_fallback"):
            p = paths.get(key)
            if p and Path(p).exists() and Path(p).stat().st_size > 1024 * 1024:
                return (str(p), "coco", 80)

        # 3. Check for .pt files (won't work with dnn but good to report)
        pt_path = paths.get("yolo_pt")
        if pt_path and Path(pt_path).exists():
            return (str(pt_path), "pt_only", 80)

        return None

    def _load_best_model(self):
        """Load the best available model."""
        result = self._find_model()
        if not result:
            self.loaded = False
            self.net = None
            self.model_type = "none"
            self.status = "MODEL MISSING — run download_models.py or train_gods_eye.py"
            return

        model_path, model_type, num_classes = result

        if model_type == "pt_only":
            self.loaded = False
            self.net = None
            self.model_type = "none"
            self.status = f"MODEL FORMAT NOT ONNX: {Path(model_path).name} — run download_models.py"
            return

        try:
            self.net = cv2.dnn.readNetFromONNX(model_path)
            try:
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            except Exception:
                pass

            self.loaded = True
            self.model_path = model_path
            self.model_type = model_type
            self.num_classes = num_classes
            self.class_names = list(Config.DETECTION_CLASSES[:num_classes]) if model_type == "custom" else COCO_NAMES[:num_classes]

            size_mb = Path(model_path).stat().st_size / (1024 * 1024)
            type_label = "CUSTOM" if model_type == "custom" else "COCO"
            self.status = f"READY ({type_label}) — {Path(model_path).name} ({size_mb:.1f}MB)"
        except Exception as exc:
            self.loaded = False
            self.net = None
            self.model_type = "none"
            self.status = f"LOAD FAIL: {type(exc).__name__}"

    def reload(self):
        """Reload model (e.g., after training/downloading)."""
        self._load_best_model()

    def detect(self, frame: np.ndarray, conf_threshold: float = None,
               nms_threshold: float = None) -> list[DetectionResult]:
        """
        Run detection on a frame.
        Returns list of DetectionResult objects.
        """
        if not self.loaded or self.net is None:
            return []

        conf_threshold = conf_threshold or Config.YOLO_CONF_THRESHOLD
        nms_threshold = nms_threshold or Config.YOLO_NMS_THRESHOLD

        h, w = frame.shape[:2]
        input_size = Config.YOLO_INPUT_SIZE

        try:
            blob = cv2.dnn.blobFromImage(
                frame, 1.0 / 255.0, (input_size, input_size),
                swapRB=True, crop=False,
            )
            self.net.setInput(blob)
            output = self.net.forward()

            detections = self._parse_output(output, w, h, conf_threshold, nms_threshold)
            return detections[: Config.YOLO_MAX_DETECTIONS]

        except Exception:
            return []

    def _parse_output(self, output, frame_w: int, frame_h: int,
                      conf_threshold: float, nms_threshold: float) -> list[DetectionResult]:
        """Parse YOLO output tensor into DetectionResult objects."""
        out = output[0] if isinstance(output, (tuple, list)) else output
        out = np.squeeze(out)

        if out.ndim != 2:
            return []

        # Handle different output formats
        # Custom model: [num_detections, 4 + num_classes]
        # COCO model: [84, num_detections] transposed
        if out.shape[0] < out.shape[1] and out.shape[0] in (84, 85, 116, self.num_classes + 4):
            out = out.T

        num_output_classes = out.shape[1] - 4 if out.shape[1] > 4 else 0
        detections = []
        x_factor = frame_w / float(Config.YOLO_INPUT_SIZE)
        y_factor = frame_h / float(Config.YOLO_INPUT_SIZE)

        for row in out:
            if row.shape[0] < 5:
                continue

            scores = row[4:]
            if len(scores) == 0:
                continue

            class_id = int(np.argmax(scores))
            conf = float(scores[class_id])
            if conf < conf_threshold:
                continue

            cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            x1 = int((cx - bw / 2) * x_factor)
            y1 = int((cy - bh / 2) * y_factor)
            x2 = int((cx + bw / 2) * x_factor)
            y2 = int((cy + bh / 2) * y_factor)

            x1 = max(0, min(frame_w - 1, x1))
            y1 = max(0, min(frame_h - 1, y1))
            x2 = max(0, min(frame_w - 1, x2))
            y2 = max(0, min(frame_h - 1, y2))

            box_w = x2 - x1
            box_h = y2 - y1
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2

            # Map class ID to Gods-Eye label
            label = self._map_class(class_id, conf, (x1, y1, box_w, box_h), frame_h)

            detections.append(DetectionResult(
                class_id=self.class_names.index(label) if label in self.class_names else 0,
                class_label=label,
                confidence=conf,
                bbox=(x1, y1, box_w, box_h),
                center=(center_x, center_y),
                area=box_w * box_h,
            ))

        if not detections:
            return []

        # NMS
        boxes = [[d.bbox[0], d.bbox[1], d.bbox[2], d.bbox[3]] for d in detections]
        scores = [d.confidence for d in detections]
        idxs = cv2.dnn.NMSBoxes(boxes, scores, conf_threshold, nms_threshold)

        if idxs is None or len(idxs) == 0:
            return []

        return [detections[int(i)] for i in np.array(idxs).flatten()]

    def _map_class(self, coco_class_id: int, conf: float,
                   bbox: tuple, frame_h: int) -> str:
        """Map COCO class ID to Gods-Eye class label."""
        if self.model_type == "custom":
            # Custom model already uses Gods-Eye classes
            if 0 <= coco_class_id < len(self.class_names):
                return self.class_names[coco_class_id]
            return "unknown"

        # COCO model: map to Gods-Eye classes
        mapped = COCO_TO_GODSEYE.get(coco_class_id)
        if mapped:
            return mapped

        # For unmapped COCO classes, use heuristic
        coco_name = COCO_NAMES[coco_class_id] if coco_class_id < len(COCO_NAMES) else "unknown"

        # Some COCO classes can be heuristically mapped
        if coco_name == "kite":
            return "kite"
        elif coco_name in ("traffic light", "fire hydrant", "stop sign", "parking meter"):
            # Street furniture — likely "unknown" or ignore
            return "unknown"

        # Fallback heuristic
        return self.heuristic.classify(bbox, frame_h, conf)

    def detect_crop(self, frame: np.ndarray, target_center: tuple,
                    pad: int = None) -> Optional[DetectionResult]:
        """Run detection on a cropped region around a target center."""
        if not self.loaded or self.net is None:
            return None

        pad = pad or Config.YOLO_CROP_PAD
        h, w = frame.shape[:2]
        cx, cy = int(target_center[0]), int(target_center[1])

        x1 = max(0, cx - pad)
        y1 = max(0, cy - pad)
        x2 = min(w, cx + pad)
        y2 = min(h, cy + pad)

        min_size = Config.YOLO_CROP_MIN_SIZE
        if x2 - x1 < min_size:
            extra = (min_size - (x2 - x1)) // 2
            x1 = max(0, x1 - extra)
            x2 = min(w, x2 + extra)
        if y2 - y1 < min_size:
            extra = (min_size - (y2 - y1)) // 2
            y1 = max(0, y1 - extra)
            y2 = min(h, y2 + extra)

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        results = self.detect(crop)
        if not results:
            return None

        # Offset back to frame coordinates
        best = results[0]
        best.bbox = (best.bbox[0] + x1, best.bbox[1] + y1, best.bbox[2], best.bbox[3])
        best.center = (best.center[0] + x1, best.center[1] + y1)
        return best
