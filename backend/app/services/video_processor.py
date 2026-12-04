
import cv2
import os
import uuid
import math
from app.core.storage import VIDEO_OUTPUT_DIR
from collections import defaultdict
from pathlib import Path

from app.services.vision_pipeline import WildlifeVisionPipeline
from app.services.video_annotator import VideoAnnotator
from app.services.animal_reid_service import animal_reid_service
from app.services.animal_feature_extractor import animal_feature_extractor
from app.services.animal_feature_database_service import animal_feature_database_service



from app.services.elephant_segmentation_service import (
    elephant_segmentation_service
)
OUTPUT_DIR = VIDEO_OUTPUT_DIR

# Keep this value consistent for every video from the same physical camera.
CAMERA_ID = "CAMERA_01"

MIN_REID_EMBEDDINGS = 1
MIN_REID_CONFIDENCE = 0.70
MAX_REID_EMBEDDINGS = 30

PROFILE_UPDATE_INTERVAL = 10

# Collision detection settings.
COLLISION_MAX_IOU = 0.35
COLLISION_MIN_CENTER_DISTANCE_RATIO = 0.20


class VideoProcessor:

    def __init__(self):
        self.pipeline = WildlifeVisionPipeline()
        self.annotator = VideoAnnotator()
        self.feature_extractor = animal_feature_extractor
        self.feature_database = animal_feature_database_service


        self.elephant_segmenter = elephant_segmentation_service
    # =========================================================
    # EMBEDDING HELPERS
    # =========================================================

    @staticmethod
    def average_embeddings(embeddings):

        if not embeddings:
            return None

        valid_embeddings = []
        expected_length = None

        for embedding in embeddings:

            if not isinstance(embedding, (list, tuple)):
                continue

            try:
                values = [float(v) for v in embedding]
            except (TypeError, ValueError):
                continue

            if not values:
                continue

            if not all(math.isfinite(v) for v in values):
                continue

            if expected_length is None:
                expected_length = len(values)

            if len(values) != expected_length:
                continue

            norm = math.sqrt(sum(v * v for v in values))

            if norm <= 1e-12:
                continue

            valid_embeddings.append([
                v / norm for v in values
            ])

        if not valid_embeddings:
            return None

        averaged = [
            sum(embedding[i] for embedding in valid_embeddings)
            / len(valid_embeddings)
            for i in range(expected_length)
        ]

        average_norm = math.sqrt(
            sum(v * v for v in averaged)
        )

        if average_norm <= 1e-12:
            return None

        return [
            v / average_norm for v in averaged
        ]

    # =========================================================
    # TRACK HELPERS
    # =========================================================

    @staticmethod
    def get_track_bbox(track):

        for key in ("bbox_xyxy", "bbox", "bounding_box"):

            bbox = track.get(key)

            if bbox is not None and len(bbox) == 4:
                return bbox

        if all(
            key in track
            for key in ("x1", "y1", "x2", "y2")
        ):
            return (
                track["x1"],
                track["y1"],
                track["x2"],
                track["y2"]
            )

        return None

    @staticmethod
    def validate_bbox(bbox, frame_width, frame_height):

        if bbox is None or len(bbox) != 4:
            return None

        try:
            x1, y1, x2, y2 = map(float, bbox)
        except (TypeError, ValueError):
            return None

        if not all(
            math.isfinite(v)
            for v in (x1, y1, x2, y2)
        ):
            return None

        if x2 <= x1 or y2 <= y1:
            return None

        x1 = max(0, min(x1, frame_width - 1))
        y1 = max(0, min(y1, frame_height - 1))
        x2 = max(0, min(x2, frame_width - 1))
        y2 = max(0, min(y2, frame_height - 1))

        if x2 <= x1 or y2 <= y1:
            return None

        if (x2 - x1) < 4 or (y2 - y1) < 4:
            return None

        return (x1, y1, x2, y2)

    @staticmethod
    def get_track_confidence(track):

        for key in (
            "confidence",
            "score",
            "detection_confidence"
        ):

            value = track.get(key)

            if value is None:
                continue

            try:
                value = float(value)

                if math.isfinite(value):
                    return max(0.0, min(1.0, value))

            except (TypeError, ValueError):
                pass

        return 0.0

    @staticmethod
    def get_track_species(track):

        return (
            track.get("class_name")
            or track.get("species")
            or "unknown"
        )

    @staticmethod
    def is_currently_observed(track):
        """
        Predicted-only tracks must not establish a collision.

        The current tracker provides detection_observed and
        track_state. Be conservative if those fields are absent.
        """

        return (
            track.get("detection_observed") is True
            or track.get("track_state") == "observed"
        )

    @staticmethod
    def calculate_bbox_iou(box_a, box_b):

        if box_a is None or box_b is None:
            return 0.0

        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        intersection_x1 = max(ax1, bx1)
        intersection_y1 = max(ay1, by1)
        intersection_x2 = min(ax2, bx2)
        intersection_y2 = min(ay2, by2)

        intersection_width = max(
            0.0,
            intersection_x2 - intersection_x1
        )

        intersection_height = max(
            0.0,
            intersection_y2 - intersection_y1
        )

        intersection_area = (
            intersection_width * intersection_height
        )

        area_a = (
            max(0.0, ax2 - ax1)
            * max(0.0, ay2 - ay1)
        )

        area_b = (
            max(0.0, bx2 - bx1)
            * max(0.0, by2 - by1)
        )

        union_area = area_a + area_b - intersection_area

        if union_area <= 1e-12:
            return 0.0

        return intersection_area / union_area

    @staticmethod
    def are_spatially_distinct(box_a, box_b):
        """
        Conservative geometric check.

        A pair is considered spatially distinct when the boxes
        have limited overlap and their centers are sufficiently
        separated relative to their sizes.

        This is a heuristic, not proof of individual identity.
        """

        if box_a is None or box_b is None:
            return False

        iou = VideoProcessor.calculate_bbox_iou(
            box_a,
            box_b
        )

        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        center_a = (
            (ax1 + ax2) / 2.0,
            (ay1 + ay2) / 2.0
        )

        center_b = (
            (bx1 + bx2) / 2.0,
            (by1 + by2) / 2.0
        )

        center_distance = math.sqrt(
            (center_a[0] - center_b[0]) ** 2
            + (center_a[1] - center_b[1]) ** 2
        )

        diagonal_a = math.sqrt(
            (ax2 - ax1) ** 2
            + (ay2 - ay1) ** 2
        )

        diagonal_b = math.sqrt(
            (bx2 - bx1) ** 2
            + (by2 - by1) ** 2
        )

        reference_diagonal = max(
            diagonal_a,
            diagonal_b,
            1.0
        )

        minimum_distance = (
            COLLISION_MIN_CENTER_DISTANCE_RATIO
            * reference_diagonal
        )

        return (
            iou < COLLISION_MAX_IOU
            and center_distance > minimum_distance
        )

    @staticmethod
    def flatten_morphology(feature_result):

        flattened = {}

        morphology = feature_result.get(
            "morphology", {}
        )

        for region_name, measurements in morphology.items():

            if not isinstance(measurements, dict):
                continue

            for measurement_name, value in measurements.items():

                if (
                    isinstance(value, (int, float))
                    and math.isfinite(value)
                ):
                    flattened[
                        f"{region_name}_{measurement_name}"
                    ] = float(value)

        ratios = feature_result.get("ratios", {})

        for ratio_name, value in ratios.items():

            if (
                isinstance(value, (int, float))
                and math.isfinite(value)
            ):
                flattened[ratio_name] = float(value)

        return flattened

    # =========================================================
    # RE-ID FEATURE BUILDER
    # =========================================================

    @staticmethod
    def build_reid_features(
        feature_result=None,
        appearance_embedding=None
    ):

        reid_features = {}

        if isinstance(appearance_embedding, (list, tuple)):

            try:
                embedding = [
                    float(value)
                    for value in appearance_embedding
                ]

                if (
                    embedding
                    and all(
                        math.isfinite(value)
                        for value in embedding
                    )
                    and any(value != 0.0 for value in embedding)
                ):
                    reid_features[
                        "appearance_embedding"
                    ] = embedding

            except (TypeError, ValueError):
                pass

        if not isinstance(feature_result, dict):
            return reid_features

        # -----------------------------------------------------
        # MORPHOLOGY
        # -----------------------------------------------------

        measurement_quality = feature_result.get(
            "measurement_quality"
        )

        # Bounding-box approximations are not anatomy.
        if measurement_quality == "mask_based":

            morphology = VideoProcessor.flatten_morphology(
                feature_result
            )

            if morphology:
                reid_features["morphology"] = morphology

        # -----------------------------------------------------
        # THERMAL
        # -----------------------------------------------------

        thermal = feature_result.get("thermal", {})

        if (
            isinstance(thermal, dict)
            and thermal.get("available")
        ):

            thermal_features = {}

            whole_animal = thermal.get(
                "whole_animal", {}
            )

            if isinstance(whole_animal, dict):

                for key, value in whole_animal.items():

                    if (
                        key.endswith("_celsius")
                        and isinstance(value, (int, float))
                        and math.isfinite(value)
                    ):
                        thermal_features[key] = float(value)

            regions = thermal.get("regions", {})

            if isinstance(regions, dict):

                for region_name, values in regions.items():

                    if not isinstance(values, dict):
                        continue

                    for key, value in values.items():

                        if (
                            key.endswith("_celsius")
                            and isinstance(value, (int, float))
                            and math.isfinite(value)
                        ):
                            thermal_features[
                                f"{region_name}_{key}"
                            ] = float(value)

            if thermal_features:
                reid_features["thermal"] = thermal_features

        return reid_features

    # =========================================================
    # PROCESS VIDEO
    # =========================================================

    def process_video(
        self,
        video_path,
        frame_interval=3,
        max_frames=3000
    ):

        if frame_interval < 1:
            raise ValueError(
                "frame_interval must be at least 1."
            )

        if max_frames < 1:
            raise ValueError(
                "max_frames must be at least 1."
            )

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                "Could not open input video."
            )

        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps and fps > 0 else 25.0

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        if width <= 0 or height <= 0:
            cap.release()
            raise RuntimeError(
                "Invalid input video dimensions."
            )

        output_filename = (
            f"nightfield_{uuid.uuid4().hex[:8]}.mp4"
        )

        output_path = str(
            OUTPUT_DIR / output_filename
        )

        session_id = str(uuid.uuid4())

        self.pipeline.reset_tracker()

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            output_path,
            fourcc,
            fps,
            (width, height)
        )

        if not writer.isOpened():

            cap.release()

            raise RuntimeError(
                "Could not create output video writer. "
                "Check OpenCV MP4 codec support."
            )

        # -----------------------------------------------------
        # VIDEO STATE
        # -----------------------------------------------------

        frame_results = []

        processed_frames = 0
        frame_index = 0

        last_tracks = []

        unique_tracks = set()
        track_species = {}

        track_animal_ids = {}
        unique_animal_ids = set()

        # Cache permanent readable IDs to avoid repeated database lookups.
        animal_display_id_cache = {}

        def get_permanent_display_id(animal_id):
            if not animal_id:
                return None

            if animal_id not in animal_display_id_cache:
                animal = animal_reid_service.registry.get_animal(
                    animal_id
                )

                animal_display_id_cache[animal_id] = (
                    animal.get("display_id")
                    if animal else None
                )

            return animal_display_id_cache[animal_id]

        identity_results = {}

        pending_identity_evidence = {}
        track_feature_profiles = {}

        feature_samples_saved = 0
        feature_sample_errors = []

        last_profile_update_count = {}

        # Track-to-track conflicts accumulated across sampled frames.
        track_conflicts = defaultdict(set)

        collision_events = []

        # -----------------------------------------------------
        # IDENTITY REGISTRATION
        # -----------------------------------------------------

        def register_pending_track(
            track_id,
            evidence,
            forbidden_animal_ids=None,
            allow_new_identity=False
        ):

            nonlocal feature_samples_saved

            if track_id in track_animal_ids:
                return True

            representative_embedding = (
                self.average_embeddings(
                    evidence["embeddings"]
                )
            )

            if representative_embedding is None:
                return False

            representative_features = dict(
                evidence.get("features") or {}
            )

            representative_features[
                "appearance_embedding"
            ] = representative_embedding

            representative_features["camera_id"] = CAMERA_ID
            representative_features["feature_version"] = 2

            identity = animal_reid_service.register_track(
                session_id=session_id,
                track_id=track_id,
                species=evidence["species"],
                confidence=evidence["confidence"],
                bbox=evidence["bbox"],
                features=representative_features,
                frame_number=evidence["frame_number"],
                timestamp_seconds=evidence["timestamp_seconds"],
                forbidden_animal_ids=(
                    forbidden_animal_ids or set()
                ),
                allow_new_identity=allow_new_identity
            )

            # A pending/ambiguous result may intentionally have no
            # permanent animal ID. Never store None in the track map or
            # pass it to the feature-sample database.
            animal_id = identity.get("animal_id")

            if animal_id is None:
                identity_results[track_id] = {
                    "animal_id": None,
                    "identity_status": identity.get(
                        "identity_status",
                        "unmatched_pending"
                    ),
                    "matched_existing": identity.get(
                        "matched_existing",
                        False
                    ),
                    "match_score": identity.get("match_score"),
                    "match_details": identity.get("match_details"),
                    "evidence_frames": evidence.get(
                        "total_embeddings",
                        len(evidence.get("embeddings", []))
                    )
                }

                print(
                    f"Re-ID pending: track={track_id}, "
                    f"status={identity_results[track_id]['identity_status']}, "
                    f"species={evidence.get('species', 'unknown')}"
                )
                return False

            track_animal_ids[track_id] = animal_id
            unique_animal_ids.add(animal_id)

            identity_results[track_id] = {
                "animal_id": animal_id,
                "identity_status": identity.get(
                    "identity_status"
                ),
                "matched_existing": identity.get(
                    "matched_existing", False
                ),
                "match_score": identity.get(
                    "match_score"
                ),
                "match_details": identity.get(
                    "match_details"
                ),
                "evidence_frames": evidence.get(
                    "total_embeddings",
                    len(evidence["embeddings"])
                )
            }

            last_profile_update_count[track_id] = (
                evidence.get("total_embeddings", 0)
            )

            # Save one representative feature sample per track.
            feature_result = evidence.get("feature_result")

            if feature_result is not None:

                try:

                    sample_result = (
                        self.feature_database.save_sample(
                            animal_id=animal_id,
                            session_id=session_id,
                            track_id=track_id,
                            species=evidence["species"],
                            confidence=evidence["confidence"],
                            feature_result=feature_result,
                            frame_number=evidence["frame_number"],
                            timestamp_seconds=evidence[
                                "timestamp_seconds"
                            ]
                        )
                    )

                    if (
                        isinstance(sample_result, dict)
                        and sample_result.get("success")
                    ):
                        feature_samples_saved += 1

                except Exception as exc:

                    feature_sample_errors.append({
                        "track_id": track_id,
                        "animal_id": animal_id,
                        "error": str(exc)
                    })

                    print(
                        f"Feature database save failed for "
                        f"track {track_id}: {exc}"
                    )

            print(
                f"Re-ID registered: track={track_id}, "
                f"animal={animal_id}, "
                f"species={evidence['species']}, "
                f"evidence={evidence.get('total_embeddings', 0)}"
            )

            return True

        # -----------------------------------------------------
        # COLLISION DETECTION
        # -----------------------------------------------------

        def collect_frame_conflicts(current_tracks):

            observed_tracks = []

            for track in current_tracks:

                if not isinstance(track, dict):
                    continue

                if not self.is_currently_observed(track):
                    continue

                track_id = track.get("track_id")

                if track_id is None:
                    continue

                track_id = str(track_id)

                species = self.get_track_species(track)

                bbox = self.validate_bbox(
                    self.get_track_bbox(track),
                    width,
                    height
                )

                if bbox is None:
                    continue

                observed_tracks.append({
                    "track_id": track_id,
                    "species": species,
                    "bbox": bbox
                })

            frame_conflicts = []

            for index, first in enumerate(observed_tracks):

                for second in observed_tracks[index + 1:]:

                    # Different species cannot share the same
                    # animal identity in this registry.
                    if first["species"] != second["species"]:
                        continue

                    if not self.are_spatially_distinct(
                        first["bbox"],
                        second["bbox"]
                    ):
                        continue

                    first_id = first["track_id"]
                    second_id = second["track_id"]

                    track_conflicts[first_id].add(second_id)
                    track_conflicts[second_id].add(first_id)

                    frame_conflicts.append(
                        (first_id, second_id)
                    )

            return frame_conflicts

        # -----------------------------------------------------
        # GET FORBIDDEN IDENTITIES FOR A TRACK
        # -----------------------------------------------------

        def get_forbidden_animal_ids(track_id):

            forbidden = set()

            for conflicting_track_id in track_conflicts.get(
                track_id,
                set()
            ):

                animal_id = track_animal_ids.get(
                    conflicting_track_id
                )

                if animal_id is not None:
                    forbidden.add(animal_id)

            return forbidden

        # -----------------------------------------------------
        # SPLIT A COLLIDING TRACK IDENTITY
        # -----------------------------------------------------

        def split_colliding_track(track_id, conflicting_track_id):

            old_animal_id = track_animal_ids.get(track_id)

            conflicting_animal_id = track_animal_ids.get(
                conflicting_track_id
            )

            if (
                old_animal_id is None
                or conflicting_animal_id is None
                or old_animal_id != conflicting_animal_id
            ):
                return False

            evidence = pending_identity_evidence.get(track_id)

            if not evidence:
                return False

            representative_embedding = (
                self.average_embeddings(
                    evidence["embeddings"]
                )
            )

            if representative_embedding is None:
                return False

            representative_features = dict(
                evidence.get("features") or {}
            )

            representative_features[
                "appearance_embedding"
            ] = representative_embedding

            representative_features["camera_id"] = CAMERA_ID
            representative_features["feature_version"] = 2

            try:

                split_result = (
                    animal_reid_service.split_track_identity(
                        session_id=session_id,
                        track_id=track_id,
                        species=evidence["species"],
                        features=representative_features,
                        confidence=evidence["confidence"],
                        bbox=evidence["bbox"],
                        frame_number=evidence["frame_number"],
                        timestamp_seconds=evidence[
                            "timestamp_seconds"
                        ],
                        video_history_id=None
                    )
                )

                if not isinstance(split_result, dict):
                    raise RuntimeError(
                        "Identity split returned an invalid result."
                    )

                new_animal_id = split_result.get("animal_id")

                if not new_animal_id:
                    raise RuntimeError(
                        "Identity split did not return an animal_id."
                    )

                track_animal_ids[track_id] = new_animal_id

                identity_results[track_id] = {
                    "animal_id": new_animal_id,
                    "identity_status": split_result.get(
                        "identity_status",
                        "new_identity"
                    ),
                    "matched_existing": False,
                    "match_score": None,
                    "match_details": {
                        "reason": "simultaneous_track_collision",
                        "previous_animal_id": old_animal_id,
                        "conflicting_track_id": conflicting_track_id
                    },
                    "evidence_frames": evidence.get(
                        "total_embeddings",
                        len(evidence["embeddings"])
                    ),
                    "identity_split": True
                }

                unique_animal_ids.clear()
                unique_animal_ids.update(
                    track_animal_ids.values()
                )

                collision_events.append({
                    "frame_number": frame_index,
                    "track_id": track_id,
                    "conflicting_track_id": conflicting_track_id,
                    "previous_animal_id": old_animal_id,
                    "new_animal_id": new_animal_id,
                    "status": "split"
                })

                print(
                    f"Identity collision resolved: "
                    f"track={track_id}, "
                    f"old_animal={old_animal_id}, "
                    f"new_animal={new_animal_id}, "
                    f"conflicts_with={conflicting_track_id}"
                )

                return True

            except Exception as exc:

                collision_events.append({
                    "frame_number": frame_index,
                    "track_id": track_id,
                    "conflicting_track_id": conflicting_track_id,
                    "animal_id": old_animal_id,
                    "status": "split_failed",
                    "error": str(exc)
                })

                print(
                    f"Identity collision split failed for "
                    f"track {track_id}: {exc}"
                )

                return False

        # =====================================================
        # VIDEO PROCESSING
        # =====================================================

        try:

            while True:

                success, frame_bgr = cap.read()

                if not success:
                    break

                if frame_index % frame_interval == 0:

                    frame_rgb = cv2.cvtColor(
                        frame_bgr,
                        cv2.COLOR_BGR2RGB
                    )

                    output = self.pipeline.process_frame(
                        frame_rgb
                    )

                    current_tracks = output.get(
                        "tracks", []
                    )

                    processed_frames += 1

                    # Detect simultaneous distinct tracks before
                    # registering or updating any identity.
                    frame_conflicts = collect_frame_conflicts(
                        current_tracks
                    )

                    # -----------------------------------------
                    # TRACK PROCESSING
                    # -----------------------------------------

                    enriched_tracks = []

                    for track in current_tracks:

                        if not isinstance(track, dict):
                            continue

                        track_id = track.get("track_id")

                        if track_id is None:
                            enriched_tracks.append(
                                dict(track)
                            )
                            continue

                        track_id = str(track_id)

                        species = self.get_track_species(
                            track
                        )

                        confidence = self.get_track_confidence(
                            track
                        )

                        raw_bbox = self.get_track_bbox(
                            track
                        )

                        bbox = self.validate_bbox(
                            raw_bbox,
                            width,
                            height
                        )

                        unique_tracks.add(track_id)
                        track_species[track_id] = species

                        # -------------------------------------
                        # FEATURE EXTRACTION
                        # -------------------------------------

                        feature_result = None
                        animal_mask = None

                        observed = self.is_currently_observed(track)

                        appearance_embedding = track.get(
                            "appearance_embedding"
                        )

                        reid_features = self.build_reid_features(
                            appearance_embedding=appearance_embedding
                        )

                        # Only actual detector observations can produce
                        # new anatomical features or Re-ID evidence.
                        if observed and bbox is not None:

                            try:
                                if species.lower() == "elephant":
                                    animal_mask = self.elephant_segmenter.get_mask(
                                        frame_rgb,
                                        bbox
                                    )

                                feature_result = self.feature_extractor.extract(
                                    image=frame_rgb,
                                    bbox=bbox,
                                    segmentation_masks=None,
                                    thermal_frame=None,
                                    animal_mask=animal_mask
                                )

                                if feature_result is not None:
                                    reid_features = self.build_reid_features(
                                        feature_result=feature_result,
                                        appearance_embedding=appearance_embedding
                                    )

                                    if track_id not in track_feature_profiles:
                                        track_feature_profiles[track_id] = (
                                            feature_result
                                        )

                            except Exception as exc:
                                print(
                                    f"Feature extraction failed for "
                                    f"track {track_id}: {exc}"
                                )

                                feature_result = None
                                animal_mask = None

                                reid_features = self.build_reid_features(
                                    appearance_embedding=appearance_embedding
                                )

                        elif bbox is None:
                            print(
                                f"Skipping feature extraction for track "
                                f"{track_id}: invalid bounding box {raw_bbox}"
                            )
                        # -------------------------------------
                        # INITIALIZE TRACK EVIDENCE
                        # -------------------------------------

                        evidence = (
                            pending_identity_evidence.setdefault(
                                track_id,
                                {
                                    "embeddings": [],
                                    "total_embeddings": 0,
                                    "species": species,
                                    "confidence": confidence,
                                    "bbox": bbox,
                                    "features": {},
                                    "feature_result": None,
                                    "frame_number": frame_index,
                                    "timestamp_seconds": round(
                                        frame_index / fps,
                                        2
                                    )
                                }
                            )
                        )

                        # -------------------------------------
                        # COLLECT VALID EMBEDDINGS
                        # -------------------------------------

                        valid_embedding = None

                        if (
                            observed
                            and bbox is not None
                            and isinstance(
                                appearance_embedding,
                                (list, tuple)
                            )
                            and confidence >= MIN_REID_CONFIDENCE
                        ):

                            try:

                                embedding_values = [
                                    float(value)
                                    for value in appearance_embedding
                                ]

                                if (
                                    embedding_values
                                    and all(
                                        math.isfinite(value)
                                        for value in embedding_values
                                    )
                                    and any(
                                        value != 0.0
                                        for value in embedding_values
                                    )
                                ):
                                    valid_embedding = (
                                        embedding_values
                                    )

                            except (TypeError, ValueError):
                                valid_embedding = None

                        if valid_embedding is not None:

                            evidence["embeddings"].append(
                                valid_embedding
                            )

                            evidence["total_embeddings"] += 1

                            evidence["embeddings"] = (
                                evidence["embeddings"][
                                    -MAX_REID_EMBEDDINGS:
                                ]
                            )

                        # -------------------------------------
                        # UPDATE REPRESENTATIVE OBSERVATION
                        # -------------------------------------

                        if confidence >= evidence["confidence"]:

                            evidence["confidence"] = confidence
                            evidence["species"] = species
                            evidence["bbox"] = bbox

                            evidence["frame_number"] = frame_index

                            evidence["timestamp_seconds"] = round(
                                frame_index / fps,
                                2
                            )

                            evidence["features"] = dict(
                                reid_features
                            )

                            evidence["feature_result"] = (
                                feature_result
                            )

                        evidence["features"]["camera_id"] = (
                            CAMERA_ID
                        )

                        evidence["features"]["feature_version"] = 2

                        # -------------------------------------
                        # -------------------------------------
                        # REGISTER IDENTITY BEFORE ANNOTATION
                        # -------------------------------------

                        # Register as soon as valid appearance evidence
                        # is available. This happens before the frame is
                        # passed to the video annotator.

                        if (
                            track_id not in track_animal_ids
                            and evidence["total_embeddings"] >= MIN_REID_EMBEDDINGS
                        ):
                            forbidden_ids = get_forbidden_animal_ids(track_id)

                            register_pending_track(
                                track_id=track_id,
                                evidence=evidence,
                                forbidden_animal_ids=forbidden_ids,
                                allow_new_identity=True
                            )

                        # COLLISION REVIEW
                        # -------------------------------------

                        if track_id in track_animal_ids:

                            for conflicting_track_id in sorted(
                                track_conflicts.get(track_id, set())
                            ):

                                if track_id >= conflicting_track_id:
                                    continue

                                current_animal_id = track_animal_ids.get(
                                    track_id
                                )

                                conflicting_animal_id = track_animal_ids.get(
                                    conflicting_track_id
                                )

                                if (
                                    current_animal_id is not None
                                    and current_animal_id == conflicting_animal_id
                                ):

                                    collision_events.append({
                                        "frame_number": frame_index,
                                        "track_id": track_id,
                                        "conflicting_track_id": conflicting_track_id,
                                        "animal_id": current_animal_id,
                                        "status": "identity_conflict_review_required"
                                    })

                                    print(
                                        f"Potential identity collision: "
                                        f"{track_id} and {conflicting_track_id} "
                                        f"share {current_animal_id}"
                                    )

                        # -------------------------------------
                        # IDENTITY REGISTRATION IS DEFERRED.
                        # Collect evidence throughout the video first.
                        # Each track is registered once at end-of-video.
                        # This prevents an early unmatched_pending result
                        # from being cached before new-ID creation is allowed.

                        # ENRICH TRACK
                        # -------------------------------------

                        enriched_track = dict(track)

                        identity_info = identity_results.get(
                            track_id, {}
                        )

                        enriched_track["animal_id"] = (
                            track_animal_ids.get(track_id)
                        )

                        enriched_track["display_id"] = (
                            get_permanent_display_id(
                                enriched_track["animal_id"]
                            )
                        )

                        enriched_track["identity_status"] = (
                            identity_info.get(
                                "identity_status",
                                "pending"
                            )
                        )

                        enriched_track["matched_existing"] = (
                            identity_info.get(
                                "matched_existing",
                                False
                            )
                        )

                        enriched_track["match_score"] = (
                            identity_info.get("match_score")
                        )

                        enriched_track["match_details"] = (
                            identity_info.get("match_details")
                        )

                        enriched_track["bbox_xyxy"] = bbox

                        if feature_result is not None:
                            enriched_track["features"] = feature_result

                        enriched_tracks.append(enriched_track)
                    last_tracks = enriched_tracks

                    # -----------------------------------------
                    # SAVE FRAME RESULT
                    # -----------------------------------------

                    frame_results.append({
                        "frame": frame_index,
                        "timestamp_seconds": round(
                            frame_index / fps,
                            2
                        ),
                        "detections": output.get(
                            "detections", []
                        ),
                        "tracks": last_tracks
                    })

                # ---------------------------------------------
                # ANNOTATE FRAME
                # ---------------------------------------------

                annotated_frame = self.annotator.draw_tracks(
                    frame_bgr,
                    last_tracks
                )

                if annotated_frame is None:
                    annotated_frame = frame_bgr.copy()

                if (
                    annotated_frame.shape[1] != width
                    or annotated_frame.shape[0] != height
                ):

                    annotated_frame = cv2.resize(
                        annotated_frame,
                        (width, height)
                    )

                cv2.putText(
                    annotated_frame,
                    "NIGHTFIELD | THERMAL WILDLIFE WATCH",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA
                )

                writer.write(annotated_frame)

                frame_index += 1

                if processed_frames >= max_frames:
                    break

            # =================================================
            # REGISTER SHORT TRACKS AT END OF VIDEO
            # =================================================

            for pending_track_id, evidence in (
                pending_identity_evidence.items()
            ):

                if pending_track_id in track_animal_ids:
                    continue

                if len(evidence["embeddings"]) < MIN_REID_EMBEDDINGS:

                    identity_results[pending_track_id] = {
                        "animal_id": None,
                        "identity_status": "insufficient_evidence",
                        "matched_existing": False,
                        "match_score": None,
                        "match_details": {
                            "reason": "minimum_embedding_requirement_not_met",
                            "required_embeddings": MIN_REID_EMBEDDINGS,
                            "available_embeddings": len(
                                evidence["embeddings"]
                            )
                        },
                        "evidence_frames": evidence.get(
                            "total_embeddings",
                            len(evidence["embeddings"])
                        )
                    }

                    print(
                        f"Track {pending_track_id} has only "
                        f"{len(evidence['embeddings'])} valid embeddings; "
                        f"{MIN_REID_EMBEDDINGS} required. Keeping identity pending."
                    )
                    continue

                forbidden_ids = get_forbidden_animal_ids(
                    pending_track_id
                )

                # At end-of-video, allow a sufficiently supported,
                # unambiguous unmatched track to receive a provisional ID.
                # The Re-ID service must still keep ambiguous matches pending.
                register_pending_track(
                    pending_track_id,
                    evidence,
                    forbidden_animal_ids=forbidden_ids,
                    allow_new_identity=True
                )

        finally:

            cap.release()
            writer.release()

            try:

                animal_reid_service.end_session(
                    session_id
                )

            except Exception as exc:

                print(
                    f"ReID session cleanup warning: {exc}"
                )

        # =====================================================
        # BACKFILL IDENTITIES INTO EARLIER FRAME RESULTS
        # =====================================================

        for frame_result in frame_results:

            for track in frame_result.get("tracks", []):

                track_id = track.get("track_id")

                if track_id is None:
                    continue

                track_id = str(track_id)

                identity_info = identity_results.get(
                    track_id, {}
                )

                track["animal_id"] = (
                    track_animal_ids.get(track_id)
                )

                track["display_id"] = (
                    get_permanent_display_id(track["animal_id"])
                )

                track["identity_status"] = (
                    identity_info.get(
                        "identity_status",
                        "pending"
                    )
                )

                track["matched_existing"] = (
                    identity_info.get(
                        "matched_existing",
                        False
                    )
                )

                track["match_score"] = (
                    identity_info.get("match_score")
                )

                track["match_details"] = (
                    identity_info.get("match_details")
                )

        # Recalculate unique IDs after any identity splits.
        unique_animal_ids = set(
            track_animal_ids.values()
        )

        # =====================================================
        # VALIDATE OUTPUT VIDEO
        # =====================================================

        if not os.path.exists(output_path):

            raise RuntimeError(
                f"Annotated video was not generated: {output_path}"
            )

        if os.path.getsize(output_path) == 0:

            raise RuntimeError(
                f"Annotated video is empty: {output_path}"
            )

        check_cap = cv2.VideoCapture(output_path)

        output_video_valid = check_cap.isOpened()

        output_frame_count = int(
            check_cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        check_cap.release()

        if (
            not output_video_valid
            or output_frame_count <= 0
        ):

            raise RuntimeError(
                "Annotated video exists but cannot be read "
                "or contains no frames."
            )

        # =====================================================
        # TRACK SUMMARY
        # =====================================================

        species_counts = defaultdict(int)

        for track_id in unique_tracks:

            species_counts[
                track_species.get(track_id, "unknown")
            ] += 1

        # =====================================================
        # ANIMAL SUMMARY
        # =====================================================

        animal_species_counts = defaultdict(int)

        for animal_id in unique_animal_ids:

            animal = animal_reid_service.registry.get_animal(
                animal_id
            )

            species = (
                animal.get("species", "unknown")
                if animal
                else "unknown"
            )

            animal_species_counts[species] += 1

        # =====================================================
        # FEATURE SUMMARY
        # =====================================================

        feature_summary = {}

        for track_id, feature_result in (
            track_feature_profiles.items()
        ):

            feature_summary[track_id] = {
                "animal_id": track_animal_ids.get(track_id),
                "features": feature_result
            }

        # =====================================================
        # RETURN
        # =====================================================

        return {
            "session_id": session_id,

            "video_info": {
                "fps": fps,
                "total_frames": total_frames,
                "processed_frames": processed_frames,
                "output_frames": output_frame_count,
                "width": width,
                "height": height,
                "duration_seconds": round(
                    total_frames / fps,
                    2
                )
            },

            "summary": {
                "unique_tracks": len(unique_tracks),
                "species_track_counts": dict(species_counts),
                "unique_animals": len(unique_animal_ids),
                "animal_species_counts": dict(
                    animal_species_counts
                )
            },

            "animal_id_summary": {
                "animals": sorted(unique_animal_ids),
                "track_mapping": track_animal_ids,
                "identities": identity_results,
                "collision_events": collision_events
            },

            "feature_summary": feature_summary,

            "feature_database_summary": {
                "samples_saved": feature_samples_saved,
                "save_errors": feature_sample_errors
            },

            "annotated_video": {
                "filename": output_filename,
                "path": output_path,
                "download_url": (
                    f"/api/ml/videos/{output_filename}"
                )
            },

            "frames": frame_results
        }


# Global processor instance
video_processor = VideoProcessor()

