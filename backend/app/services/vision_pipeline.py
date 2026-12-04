from collections import Counter

from app.services.detector import FasterRCNNDetector
from app.services.tracker import WildlifeTracker


class WildlifeVisionPipeline:
    """Runs per-frame wildlife detection and class-aware multi-object tracking."""

    def __init__(self):
        self.detector = FasterRCNNDetector()
        self.tracker = WildlifeTracker()

    def reset_tracker(self):
        self.tracker.reset()

    def process_frame(self, frame):
        if frame is None:
            raise ValueError("process_frame received an empty frame.")

        detections = self.detector.detect(frame)
        tracks = self.tracker.update(detections, frame)

        detection_counts = Counter(
            item.get("class_name", "unknown") for item in detections
        )
        visible_track_counts = Counter(
            item.get("class_name", "unknown") for item in tracks
            if item.get("detection_observed", False)
        )

        return {
            "detector": "Nightfield YOLO",
            "tracker": "Class-aware DeepSORT",
            "detections": detections,
            "tracks": tracks,
            "detection_counts": dict(detection_counts),
            "visible_track_counts": dict(visible_track_counts),
            "unique_track_counts": self.tracker.get_unique_counts(),
        }
