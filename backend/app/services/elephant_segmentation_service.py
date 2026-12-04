from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SEGMENTATION_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "wildlife"
    / "elephant_segmentation_v1_best.pt"
)


class ElephantSegmentationService:

    def __init__(self):
        self.model = None

    def load_model(self):
        if self.model is not None:
            return

        if not SEGMENTATION_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Elephant segmentation model not found: "
                f"{SEGMENTATION_MODEL_PATH}"
            )

        self.model = YOLO(str(SEGMENTATION_MODEL_PATH))

        if self.model.task != "segment":
            raise RuntimeError(
                f"Expected segmentation model, got {self.model.task}"
            )

        print("Elephant segmentation model loaded:", SEGMENTATION_MODEL_PATH)

    def get_mask(self, frame_rgb, bbox):

        if frame_rgb is None or not isinstance(frame_rgb, np.ndarray):
            return None

        if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
            return None

        self.load_model()

        frame_height, frame_width = frame_rgb.shape[:2]

        try:
            x1, y1, x2, y2 = map(int, bbox)
        except (TypeError, ValueError):
            return None

        x1 = max(0, min(x1, frame_width))
        x2 = max(0, min(x2, frame_width))
        y1 = max(0, min(y1, frame_height))
        y2 = max(0, min(y2, frame_height))

        if x2 <= x1 or y2 <= y1:
            return None

        crop_rgb = frame_rgb[y1:y2, x1:x2]

        if crop_rgb.size == 0:
            return None

        crop_bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)

        results = self.model.predict(
            source=crop_bgr,
            imgsz=640,
            conf=0.25,
            verbose=False
        )

        if not results:
            return None

        result = results[0]

        if result.masks is None or result.boxes is None:
            return None

        mask_data = result.masks.data

        if mask_data is None or len(mask_data) == 0:
            return None

        confidences = (
            result.boxes.conf.detach().cpu().numpy()
            if result.boxes.conf is not None
            else np.ones(len(mask_data), dtype=np.float32)
        )

        best_index = int(np.argmax(confidences))

        selected_mask = (
            mask_data[best_index].detach().cpu().numpy()
        )

        crop_height, crop_width = crop_rgb.shape[:2]

        selected_mask = cv2.resize(
            selected_mask.astype(np.float32),
            (crop_width, crop_height),
            interpolation=cv2.INTER_NEAREST
        )

        selected_mask = (
            selected_mask > 0.5
        ).astype(np.uint8) * 255

        if not np.any(selected_mask):
            return None

        full_mask = np.zeros(
            (frame_height, frame_width),
            dtype=np.uint8
        )

        full_mask[y1:y2, x1:x2] = selected_mask

        return full_mask


elephant_segmentation_service = ElephantSegmentationService()
