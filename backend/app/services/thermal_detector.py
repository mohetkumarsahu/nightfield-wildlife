
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO


class ThermalWildlifeDetector:
    """
    Thermal wildlife detection service.

    Features:
    - Full-frame inference
    - Tiled inference for small/distant animals
    - Overlapping tiles
    - Global duplicate suppression
    - Confidence filtering
    - Bounding-box validation
    - Optional ROI filtering
    """

    def __init__(
        self,
        model_path="models/wildlife_best.pt",
        confidence_threshold=0.20,
        iou_threshold=0.45,
        image_size=960,
        max_detections=100,
        tile_size=640,
        tile_overlap=0.25,
        min_box_area=64,
        min_box_side=6,
        max_aspect_ratio=8.0,
        agnostic_nms=False,
        use_tiled_inference=True,
        wildlife_classes=None,
        roi=None,
        device=None
    ):
        self.model_path = str(model_path)
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.image_size = image_size
        self.max_detections = max_detections

        self.tile_size = tile_size
        self.tile_overlap = tile_overlap

        self.min_box_area = min_box_area
        self.min_box_side = min_box_side
        self.max_aspect_ratio = max_aspect_ratio

        self.agnostic_nms = agnostic_nms
        self.use_tiled_inference = use_tiled_inference

        self.wildlife_classes = wildlife_classes
        self.roi = roi
        self.device = device

        if not Path(self.model_path).exists():
            raise FileNotFoundError(
                f"Wildlife model not found: {self.model_path}"
            )

        self.model = YOLO(self.model_path)

        self.class_names = self.model.names

    # ---------------------------------------------------------
    # ROI
    # ---------------------------------------------------------

    def set_roi(self, roi):
        """
        ROI format: (x1, y1, x2, y2)
        Pixel coordinates.
        Set to None to disable ROI.
        """
        self.roi = roi

    def is_inside_roi(self, bbox, image_width, image_height):
        if self.roi is None:
            return True

        x1, y1, x2, y2 = bbox

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        rx1, ry1, rx2, ry2 = self.roi

        return (
            rx1 <= center_x <= rx2
            and ry1 <= center_y <= ry2
        )

    # ---------------------------------------------------------
    # Tile generation
    # ---------------------------------------------------------

    def generate_tiles(self, image):
        height, width = image.shape[:2]

        if width <= self.tile_size and height <= self.tile_size:
            return [(image, 0, 0)]

        stride = max(
            1,
            int(self.tile_size * (1 - self.tile_overlap))
        )

        tiles = []
        y_positions = list(range(0, max(height - self.tile_size, 0) + 1, stride))
        x_positions = list(range(0, max(width - self.tile_size, 0) + 1, stride))

        if not y_positions or y_positions[-1] != height - self.tile_size:
            y_positions.append(max(0, height - self.tile_size))

        if not x_positions or x_positions[-1] != width - self.tile_size:
            x_positions.append(max(0, width - self.tile_size))

        for y in sorted(set(y_positions)):
            for x in sorted(set(x_positions)):
                x2 = min(x + self.tile_size, width)
                y2 = min(y + self.tile_size, height)

                tile = image[y:y2, x:x2]

                if tile.size > 0:
                    tiles.append((tile, x, y))

        return tiles

    # ---------------------------------------------------------
    # Model inference
    # ---------------------------------------------------------

    def run_model(self, image, offset_x=0, offset_y=0):
        predictions = self.model.predict(
            source=image,
            imgsz=self.image_size,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            max_det=self.max_detections,
            agnostic_nms=self.agnostic_nms,
            device=self.device,
            verbose=False
        )

        detections = []

        if not predictions:
            return detections

        result = predictions[0]

        if result.boxes is None or len(result.boxes) == 0:
            return detections

        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)

        for box, confidence, class_id in zip(boxes, scores, classes):
            x1, y1, x2, y2 = box

            x1 += offset_x
            y1 += offset_y
            x2 += offset_x
            y2 += offset_y

            class_name = self.class_names.get(
                int(class_id), str(class_id)
            )

            if self.wildlife_classes is not None:
                allowed = {
                    str(name).lower()
                    for name in self.wildlife_classes
                }

                if class_name.lower() not in allowed:
                    continue

            detections.append({
                "bbox_xyxy": [
                    float(x1),
                    float(y1),
                    float(x2),
                    float(y2)
                ],
                "confidence": float(confidence),
                "class_id": int(class_id),
                "class_name": str(class_name)
            })

        return detections

    # ---------------------------------------------------------
    # Bounding box validation
    # ---------------------------------------------------------

    def filter_boxes(self, detections, image_shape):
        height, width = image_shape[:2]
        filtered = []

        for detection in detections:
            x1, y1, x2, y2 = detection["bbox_xyxy"]

            x1 = max(0, min(float(x1), width - 1))
            y1 = max(0, min(float(y1), height - 1))
            x2 = max(0, min(float(x2), width - 1))
            y2 = max(0, min(float(y2), height - 1))

            box_width = x2 - x1
            box_height = y2 - y1

            if box_width <= 0 or box_height <= 0:
                continue

            if box_width < self.min_box_side:
                continue

            if box_height < self.min_box_side:
                continue

            area = box_width * box_height

            if area < self.min_box_area:
                continue

            aspect_ratio = max(
                box_width / box_height,
                box_height / box_width
            )

            if aspect_ratio > self.max_aspect_ratio:
                continue

            bbox = [x1, y1, x2, y2]

            if not self.is_inside_roi(bbox, width, height):
                continue

            detection["bbox_xyxy"] = bbox
            filtered.append(detection)

        return filtered

    # ---------------------------------------------------------
    # IoU
    # ---------------------------------------------------------

    @staticmethod
    def calculate_iou(box_a, box_b):
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        intersection_x1 = max(ax1, bx1)
        intersection_y1 = max(ay1, by1)
        intersection_x2 = min(ax2, bx2)
        intersection_y2 = min(ay2, by2)

        intersection_width = max(
            0, intersection_x2 - intersection_x1
        )
        intersection_height = max(
            0, intersection_y2 - intersection_y1
        )

        intersection_area = (
            intersection_width * intersection_height
        )

        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

        union_area = area_a + area_b - intersection_area

        if union_area <= 0:
            return 0.0

        return intersection_area / union_area

    # ---------------------------------------------------------
    # Global duplicate suppression
    # ---------------------------------------------------------

    def merge_detections(self, detections):
        if not detections:
            return []

        detections = sorted(
            detections,
            key=lambda item: item["confidence"],
            reverse=True
        )

        kept = []

        for candidate in detections:
            duplicate = False

            for existing in kept:
                if not self.agnostic_nms:
                    if candidate["class_id"] != existing["class_id"]:
                        continue

                iou = self.calculate_iou(
                    candidate["bbox_xyxy"],
                    existing["bbox_xyxy"]
                )

                if iou >= self.iou_threshold:
                    duplicate = True
                    break

            if not duplicate:
                kept.append(candidate)

            if len(kept) >= self.max_detections:
                break

        return kept

    # ---------------------------------------------------------
    # Full-frame detection
    # ---------------------------------------------------------

    def detect_full_frame(self, image):
        detections = self.run_model(image)
        detections = self.filter_boxes(detections, image.shape)
        detections = self.merge_detections(detections)

        return detections

    # ---------------------------------------------------------
    # Tiled detection
    # ---------------------------------------------------------

    def detect_tiled(self, image):
        tiles = self.generate_tiles(image)
        all_detections = []

        for tile, offset_x, offset_y in tiles:
            tile_detections = self.run_model(
                tile,
                offset_x=offset_x,
                offset_y=offset_y
            )

            all_detections.extend(tile_detections)

        all_detections = self.filter_boxes(
            all_detections,
            image.shape
        )

        all_detections = self.merge_detections(
            all_detections
        )

        return all_detections

    # ---------------------------------------------------------
    # Main detection method
    # ---------------------------------------------------------

    def detect(self, image, use_tiled=None):
        """
        Input:
            image - BGR or RGB image from OpenCV.

        Returns:
            List of detections with:
                bbox_xyxy
                confidence
                class_id
                class_name
        """

        if image is None or not isinstance(image, np.ndarray):
            raise ValueError("Invalid image provided.")

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected a 3-channel image.")

        if use_tiled is None:
            use_tiled = self.use_tiled_inference

        if use_tiled:
            detections = self.detect_tiled(image)
        else:
            detections = self.detect_full_frame(image)

        detections = sorted(
            detections,
            key=lambda item: item["confidence"],
            reverse=True
        )

        return detections

    # ---------------------------------------------------------
    # Visualization helper
    # ---------------------------------------------------------

    @staticmethod
    def draw_detections(image, detections):
        output = image.copy()

        for detection in detections:
            x1, y1, x2, y2 = map(
                int, detection["bbox_xyxy"]
            )

            confidence = detection["confidence"]
            class_name = detection["class_name"]

            label = f"{class_name} {confidence:.2f}"

            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                output,
                label,
                (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )

        return output
