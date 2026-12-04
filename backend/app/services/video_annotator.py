import cv2
import math


class VideoAnnotator:
    """Draws validated track boxes, species-prefixed IDs and a count header."""

    SPECIES_COLORS = {
        "elephant": (255, 180, 0),
        "buffalo": (0, 200, 255),
        "rhino": (180, 0, 255),
        "zebra": (0, 220, 0),
    }

    def __init__(self):
        self.box_thickness = 2
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.55
        self.text_thickness = 2
        self.padding = 5

    @staticmethod
    def get_bbox(track):
        for key in ("bbox_xyxy", "bbox", "bounding_box"):
            bbox = track.get(key)
            if bbox is not None and len(bbox) == 4:
                return bbox
        if all(key in track for key in ("x1", "y1", "x2", "y2")):
            return track["x1"], track["y1"], track["x2"], track["y2"]
        return None

    @staticmethod
    def validate_bbox(bbox, frame_width, frame_height):
        if bbox is None or len(bbox) != 4:
            return None
        try:
            x1, y1, x2, y2 = map(float, bbox)
        except (TypeError, ValueError):
            return None

        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            return None
        if x2 <= x1 or y2 <= y1:
            return None

        x1 = max(0, min(round(x1), frame_width - 1))
        y1 = max(0, min(round(y1), frame_height - 1))
        x2 = max(0, min(round(x2), frame_width - 1))
        y2 = max(0, min(round(y2), frame_height - 1))
        if x2 <= x1 or y2 <= y1:
            return None
        return x1, y1, x2, y2

    @staticmethod
    def safe_score(value):
        try:
            value = float(value)
            if math.isfinite(value) and 0.0 <= value <= 1.0:
                return value
        except (TypeError, ValueError):
            pass
        return None

    @staticmethod
    def get_track_color(track):
        species = str(
            track.get("species") or track.get("class_name") or ""
        ).lower()
        return VideoAnnotator.SPECIES_COLORS.get(species, (0, 200, 255))

    @staticmethod
    def build_label(track):
        species = str(
            track.get("class_name") or track.get("species") or "Animal"
        ).upper()
        # Only permanent registry display IDs are shown as animal identities.
        # Pending tracks must not expose internal database IDs as permanent IDs.
        display_id = track.get("display_id") or "PENDING"

        confidence = VideoAnnotator.safe_score(track.get("confidence"))
        state = (
            "LIVE"
            if track.get("detection_observed", True)
            else "PREDICTED"
        )

        parts = [species, str(display_id)]
        if confidence is not None and state == "LIVE":
            parts.append(f"{confidence:.2f}")
        parts.append(state)
        return " | ".join(parts)

    def draw_tracks(self, frame, tracks):
        if frame is None:
            return frame

        annotated = frame.copy()
        height, width = annotated.shape[:2]

        for track in tracks or []:
            if not isinstance(track, dict):
                continue
            bbox = self.validate_bbox(self.get_bbox(track), width, height)
            if bbox is None:
                continue

            x1, y1, x2, y2 = bbox
            color = self.get_track_color(track)
            label = self.build_label(track)

            cv2.rectangle(
                annotated, (x1, y1), (x2, y2),
                color, self.box_thickness
            )

            (text_width, text_height), baseline = cv2.getTextSize(
                label, self.font, self.font_scale, self.text_thickness
            )
            label_x = max(0, min(x1, width - text_width - 2 * self.padding))
            label_y = y1 - text_height - baseline - 2 * self.padding
            if label_y < 0:
                label_y = min(
                    height - text_height - baseline - 2 * self.padding,
                    y1 + 2
                )

            right = min(width - 1, label_x + text_width + 2 * self.padding)
            bottom = min(
                height - 1,
                label_y + text_height + baseline + 2 * self.padding
            )
            cv2.rectangle(
                annotated, (label_x, label_y), (right, bottom), color, -1
            )
            cv2.putText(
                annotated,
                label,
                (label_x + self.padding, label_y + text_height + self.padding),
                self.font,
                self.font_scale,
                (0, 0, 0),
                self.text_thickness,
                cv2.LINE_AA,
            )

        return annotated

    @staticmethod
    def draw_system_header(frame, counts=None):
        if frame is None:
            return frame

        annotated = frame.copy()
        counts = counts or {}
        parts = ["NIGHTFIELD"]
        for species in ("elephant", "buffalo", "rhino", "zebra"):
            count = counts.get(species, 0)
            if count:
                code = {
                    "elephant": "ELE",
                    "buffalo": "BUF",
                    "rhino": "RHI",
                    "zebra": "ZEB",
                }[species]
                parts.append(f"{code}: {count}")

        header = " | ".join(parts)
        cv2.rectangle(annotated, (0, 0), (annotated.shape[1] - 1, 42), (20, 20, 20), -1)
        cv2.putText(
            annotated,
            header,
            (16, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return annotated
