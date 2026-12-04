import math
from pathlib import Path

import cv2
from ultralytics import YOLO

from app.core.config import DEVICE, DETECTION_THRESHOLD


class FasterRCNNDetector:
    """
    Backwards-compatible wrapper around the trained Nightfield YOLO model.

    Input: RGB NumPy frame.
    Output: validated XYXY detections in original image coordinates.
    """

    IMAGE_SIZE = 960
    NMS_IOU = 0.55
    MAX_DETECTIONS = 100

    # Remove near-identical same-class boxes that survive model NMS.
    # A high threshold helps avoid suppressing nearby individual elephants.
    DUPLICATE_IOU = 0.90

    EXPECTED_CLASSES = {
        "buffalo", "elephant", "rhino", "zebra"
    }

    def __init__(self):
        project_root = Path(__file__).resolve().parents[2]
        self.model_path = (
            project_root / "models" / "wildlife" / "best_run1.pt"
        )

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Wildlife model not found: {self.model_path}"
            )

        self.device = str(DEVICE)
        self.confidence_threshold = float(DETECTION_THRESHOLD)

        if not 0.0 < self.confidence_threshold < 1.0:
            raise ValueError(
                "DETECTION_THRESHOLD must be between 0 and 1."
            )

        self.model = YOLO(str(self.model_path))

        self.class_names = {
            int(class_id): str(name).strip().lower()
            for class_id, name in self.model.names.items()
        }

        if set(self.class_names.values()) != self.EXPECTED_CLASSES:
            raise ValueError(
                "Unexpected model classes: "
                f"{self.class_names}"
            )

        print(f"Wildlife YOLO detector loaded on {self.device}")
        print(f"Model: {self.model_path}")
        print(f"Classes: {self.class_names}")

    @staticmethod
    def _valid_box(x1, y1, x2, y2, width, height):
        try:
            values = tuple(
                float(v) for v in (x1, y1, x2, y2)
            )
        except (TypeError, ValueError):
            return None

        if not all(math.isfinite(v) for v in values):
            return None

        x1, y1, x2, y2 = values

        x1 = max(0.0, min(x1, width - 1.0))
        y1 = max(0.0, min(y1, height - 1.0))
        x2 = max(0.0, min(x2, width - 1.0))
        y2 = max(0.0, min(y2, height - 1.0))

        if x2 <= x1 or y2 <= y1:
            return None

        if x2 - x1 < 4 or y2 - y1 < 4:
            return None

        return [x1, y1, x2, y2]

    @staticmethod
    def _iou(box_a, box_b):
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)

        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)

        intersection = iw * ih

        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

        union = area_a + area_b - intersection

        return intersection / union if union > 1e-12 else 0.0

    def _remove_duplicate_boxes(self, detections):
        """
        Suppress only near-identical boxes of the same species.
        Different species and partially overlapping animals are retained.
        """

        detections = sorted(
            detections,
            key=lambda item: item["confidence"],
            reverse=True
        )

        kept = []

        for candidate in detections:
            duplicate = False

            for existing in kept:
                if candidate["class_name"] != existing["class_name"]:
                    continue

                if (
                    self._iou(
                        candidate["bbox_xyxy"],
                        existing["bbox_xyxy"]
                    ) >= self.DUPLICATE_IOU
                ):
                    duplicate = True
                    break

            if not duplicate:
                kept.append(candidate)

        return kept

    def detect(self, frame):
        if frame is None:
            return []

        if not hasattr(frame, "shape") or len(frame.shape) != 3:
            raise ValueError(
                "Detector expects an HxWx3 RGB frame."
            )

        if frame.shape[2] != 3:
            raise ValueError(
                "Detector expects exactly three color channels."
            )

        height, width = frame.shape[:2]

        if height < 2 or width < 2:
            return []

        # Ultralytics NumPy image input is interpreted as BGR.
        frame_bgr = cv2.cvtColor(
            frame,
            cv2.COLOR_RGB2BGR
        )

        predictions = self.model.predict(
            source=frame_bgr,
            imgsz=self.IMAGE_SIZE,
            conf=self.confidence_threshold,
            iou=self.NMS_IOU,
            max_det=self.MAX_DETECTIONS,
            device=self.device,
            agnostic_nms=False,
            verbose=False
        )

        detections = []

        for prediction in predictions:
            boxes = prediction.boxes

            if boxes is None or len(boxes) == 0:
                continue

            xyxy = boxes.xyxy.detach().cpu().tolist()
            confidences = boxes.conf.detach().cpu().tolist()
            class_ids = boxes.cls.detach().cpu().tolist()

            for coords, confidence, raw_class_id in zip(
                xyxy, confidences, class_ids
            ):
                class_id = int(raw_class_id)
                class_name = self.class_names.get(class_id)

                confidence = float(confidence)

                if class_name is None:
                    continue

                if not math.isfinite(confidence):
                    continue

                if confidence < self.confidence_threshold:
                    continue

                bbox = self._valid_box(
                    *coords,
                    width,
                    height
                )

                if bbox is None:
                    continue

                detections.append({
                    "bbox_xyxy": bbox,
                    "confidence": confidence,
                    "class_id": class_id,
                    "class_name": class_name
                })

        detections = self._remove_duplicate_boxes(detections)

        return detections