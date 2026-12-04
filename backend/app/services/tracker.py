import math
from collections import Counter, defaultdict

import cv2
from deep_sort_realtime.deepsort_tracker import DeepSort

from app.core.config import (
    DEVICE,
    TRACKER_MAX_AGE,
    TRACKER_N_INIT
)


SPECIES_CODES = {
    "elephant": "ELE",
    "buffalo": "BUF",
    "rhino": "RHI",
    "zebra": "ZEB",
}


class WildlifeTracker:
    """
    Class-aware DeepSORT tracker.

    Temporary track IDs are session-local.
    Permanent animal identities are handled by AnimalReIDService.
    """

    def __init__(self):
        self.device = str(DEVICE)

        self.max_age = int(TRACKER_MAX_AGE)
        self.n_init = int(TRACKER_N_INIT)

        self.max_iou_distance = 0.7
        self.max_cosine_distance = 0.25
        self.nn_budget = 100

        self.trackers = {}
        self.species_counters = Counter()
        self.track_display_ids = {}
        self.seen_track_ids = defaultdict(set)

        self._initialize_trackers()

    def _new_deepsort(self):
        return DeepSort(
            max_iou_distance=self.max_iou_distance,
            max_age=self.max_age,
            n_init=self.n_init,
            nms_max_overlap=1.0,
            max_cosine_distance=self.max_cosine_distance,
            nn_budget=self.nn_budget,
            embedder="mobilenet",
            embedder_model_name=None,
            half=False,
            bgr=True,
            embedder_gpu=(self.device.lower() == "cuda")
        )

    def _initialize_trackers(self):
        self.trackers = {
            species: self._new_deepsort()
            for species in SPECIES_CODES
        }

        print(
            "Class-aware DeepSORT initialized | "
            f"Device={self.device} | "
            f"Max age={self.max_age} | "
            f"N-init={self.n_init}"
        )

    def reset(self):
        self.species_counters.clear()
        self.track_display_ids.clear()
        self.seen_track_ids.clear()

        self._initialize_trackers()

        print("Wildlife tracker reset.")

    @staticmethod
    def _validate_detection(detection):
        if not isinstance(detection, dict):
            return None

        bbox = detection.get("bbox_xyxy")

        try:
            if bbox is None or len(bbox) != 4:
                return None

            x1, y1, x2, y2 = map(float, bbox)

            confidence = float(
                detection.get("confidence", 0.0)
            )

        except (TypeError, ValueError):
            return None

        if not all(
            math.isfinite(v)
            for v in (x1, y1, x2, y2, confidence)
        ):
            return None

        if x2 <= x1 or y2 <= y1:
            return None

        if not 0.0 <= confidence <= 1.0:
            return None

        species = str(
            detection.get("class_name", "unknown")
        ).strip().lower()

        if species not in SPECIES_CODES:
            return None

        return (
            [x1, y1, x2 - x1, y2 - y1],
            confidence,
            species
        )

    @staticmethod
    def _normalize_embedding(embedding):
        if embedding is None:
            return None

        try:
            values = [float(v) for v in embedding]
        except (TypeError, ValueError):
            return None

        if not values:
            return None

        if not all(math.isfinite(v) for v in values):
            return None

        norm = math.sqrt(sum(v * v for v in values))

        if norm <= 1e-12:
            return None

        return [v / norm for v in values]

    @classmethod
    def _extract_appearance_embedding(cls, track, observed):
        # A predicted track must not contribute a fresh Re-ID sample.
        if not observed:
            return None

        try:
            return cls._normalize_embedding(
                track.get_feature()
            )
        except (AttributeError, TypeError, ValueError):
            return None

    @staticmethod
    def _track_bbox(track, detection_observed):
        if detection_observed:
            try:
                original = track.to_ltrb(
                    orig=True,
                    orig_strict=True
                )

                if original is not None:
                    return [float(v) for v in original]

            except (
                TypeError,
                AttributeError,
                ValueError
            ):
                pass

        try:
            bbox = track.to_ltrb()

            if bbox is not None:
                return [float(v) for v in bbox]

        except (
            TypeError,
            AttributeError,
            ValueError
        ):
            pass

        return None

    def _get_display_id(self, species, raw_track_id):
        key = (species, str(raw_track_id))

        if key not in self.track_display_ids:
            self.species_counters[species] += 1

            prefix = SPECIES_CODES[species]

            self.track_display_ids[key] = (
                f"{prefix} {self.species_counters[species]}"
            )

        return self.track_display_ids[key]

    def update(self, detections, frame_rgb):
        if frame_rgb is None or getattr(
            frame_rgb, "ndim", None
        ) != 3:
            raise ValueError(
                "A valid RGB frame is required."
            )

        if frame_rgb.shape[2] != 3:
            raise ValueError(
                "Expected an RGB image with three channels."
            )

        height, width = frame_rgb.shape[:2]

        frame_bgr = cv2.cvtColor(
            frame_rgb,
            cv2.COLOR_RGB2BGR
        )

        by_species = {
            species: []
            for species in SPECIES_CODES
        }

        for detection in detections or []:
            validated = self._validate_detection(detection)

            if validated is None:
                continue

            xywh, confidence, species = validated

            by_species[species].append(
                (xywh, confidence, species)
            )

        results = []

        # Update every species tracker on every frame.
        # Empty detections are important for track aging.
        for species, tracker in self.trackers.items():
            tracks = tracker.update_tracks(
                by_species[species],
                frame=frame_bgr
            )

            for track in tracks:
                if not track.is_confirmed():
                    continue

                detection_confidence = track.get_det_conf()

                detection_observed = (
                    detection_confidence is not None
                )

                bbox = self._track_bbox(
                    track,
                    detection_observed
                )

                if bbox is None or len(bbox) != 4:
                    continue

                if not all(math.isfinite(v) for v in bbox):
                    continue

                x1, y1, x2, y2 = bbox

                x1 = max(0.0, min(x1, width - 1.0))
                y1 = max(0.0, min(y1, height - 1.0))
                x2 = max(0.0, min(x2, width - 1.0))
                y2 = max(0.0, min(y2, height - 1.0))

                if x2 <= x1 or y2 <= y1:
                    continue

                raw_track_id = str(track.track_id)

                track_key = f"{species}:{raw_track_id}"

                display_id = self._get_display_id(
                    species,
                    raw_track_id
                )

                self.seen_track_ids[species].add(
                    track_key
                )

                confidence = (
                    float(detection_confidence)
                    if detection_observed
                    else 0.0
                )

                embedding = (
                    self._extract_appearance_embedding(
                        track,
                        detection_observed
                    )
                )

                results.append({
                    "track_id": track_key,
                    "display_id": display_id,
                    "bbox_xyxy": [
                        x1, y1, x2, y2
                    ],
                    "class_name": species,
                    "species": species,
                    "confidence": confidence,
                    "detection_observed": detection_observed,
                    "track_state": (
                        "observed"
                        if detection_observed
                        else "predicted"
                    ),
                    "appearance_embedding": embedding,
                    "track_confirmed": True
                })

        return results

    def get_unique_counts(self):
        return {
            species: len(track_ids)
            for species, track_ids in self.seen_track_ids.items()
            if track_ids
        }