from pathlib import Path
from ultralytics import YOLO
import logging

logger = logging.getLogger(__name__)


class WildlifeModelService:

    CLASS_NAMES = {
        0: "buffalo",
        1: "elephant",
        2: "rhino",
        3: "zebra",
    }

    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    MODEL_DIR = PROJECT_ROOT / "models" / "wildlife"

    MODEL_PATHS = {
        "run1": MODEL_DIR / "best_run1.pt",
        "run2": MODEL_DIR / "best_run2.pt",
    }

    def __init__(self, model_name="run1"):
        self.model_name = model_name
        self.model = None

        self.load_model()

    def load_model(self):
        model_path = self.MODEL_PATHS.get(self.model_name)

        if model_path is None:
            raise ValueError(
                f"Unknown model: {self.model_name}"
            )

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        logger.info("Loading wildlife model: %s", model_path)

        self.model = YOLO(str(model_path))

        actual_names = self.model.names

        logger.info("Model classes: %s", actual_names)

        if actual_names != self.CLASS_NAMES:
            logger.warning(
                "Model class mapping differs from expected mapping."
            )

        logger.info(
            "Wildlife model loaded successfully: %s",
            self.model_name
        )

    def predict(
        self,
        image,
        confidence=0.25,
        imgsz=640
    ):
        if self.model is None:
            raise RuntimeError("Wildlife model is not loaded")

        results = self.model.predict(
            source=image,
            conf=confidence,
            imgsz=imgsz,
            verbose=False
        )

        detections = []

        for result in results:
            boxes = result.boxes

            if boxes is None:
                continue

            for box in boxes:
                class_id = int(box.cls[0].item())
                score = float(box.conf[0].item())

                x1, y1, x2, y2 = (
                    box.xyxy[0].tolist()
                )

                animal_name = self.CLASS_NAMES.get(
                    class_id,
                    "unknown"
                )

                detections.append({
                    "class_id": class_id,
                    "animal": animal_name,
                    "confidence": round(score, 4),
                    "bbox": {
                        "x1": round(x1, 2),
                        "y1": round(y1, 2),
                        "x2": round(x2, 2),
                        "y2": round(y2, 2),
                    }
                })

        return detections

    def get_class_names(self):
        return self.CLASS_NAMES.copy()

    def get_model_info(self):
        return {
            "model_name": self.model_name,
            "model_path": str(
                self.MODEL_PATHS[self.model_name]
            ),
            "classes": self.CLASS_NAMES,
            "loaded": self.model is not None
        }


wildlife_model_service = WildlifeModelService(
    model_name="run1"
)