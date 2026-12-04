
import logging
from collections import Counter

from app.services.history_service import history_service


logger = logging.getLogger("nightfield.history")


class HistoryPersistenceService:

    # =====================================================
    # SAFE VALUE HELPERS
    # =====================================================

    @staticmethod
    def safe_dict(value):
        return value if isinstance(value, dict) else {}

    @staticmethod
    def safe_list(value):
        return value if isinstance(value, list) else []

    # =====================================================
    # SPECIES COUNTING
    # =====================================================

    @staticmethod
    def count_species(detections):

        counts = Counter()

        for detection in detections:

            if not isinstance(detection, dict):
                continue

            species = (
                detection.get("class_name")
                or detection.get("species")
                or "unknown"
            )

            counts[str(species)] += 1

        return dict(counts)

    # =====================================================
    # NORMALIZE RESULT
    # =====================================================

    def normalize_result(self, result, analysis_type):

        normalized = dict(result or {})

        summary = self.safe_dict(
            normalized.get("summary")
        )

        detections = self.safe_list(
            normalized.get("detections")
        )

        frames = self.safe_list(
            normalized.get("frames")
        )

        # Aggregate frame detections if top-level detections
        # are not supplied.
        if not detections and frames:

            detections = []

            for frame in frames:

                if not isinstance(frame, dict):
                    continue

                frame_detections = self.safe_list(
                    frame.get("detections")
                )

                detections.extend(frame_detections)

        # Normalize species count key
        species_counts = (
            summary.get("species_counts")
            or summary.get("species_track_counts")
        )

        if not species_counts:
            species_counts = self.count_species(
                detections
            )

        summary["species_counts"] = species_counts

        # Normalize track count
        if "unique_tracks" not in summary:

            track_ids = set()

            for frame in frames:

                if not isinstance(frame, dict):
                    continue

                tracks = self.safe_list(
                    frame.get("tracks")
                )

                for track in tracks:

                    if not isinstance(track, dict):
                        continue

                    track_id = track.get("track_id")

                    if track_id is not None:
                        track_ids.add(track_id)

            summary["unique_tracks"] = len(track_ids)

        normalized["summary"] = summary
        normalized["detections"] = detections
        normalized["frames"] = frames
        normalized["analysis_type"] = analysis_type

        return normalized

    # =====================================================
    # SAVE ANALYSIS
    # =====================================================

    def save_analysis(
        self,
        result,
        analysis_type,
        source_filename=None,
        source_path=None,
    ):

        if analysis_type not in {"image", "video"}:
            raise ValueError(
                "analysis_type must be 'image' or 'video'"
            )

        try:

            normalized = self.normalize_result(
                result=result,
                analysis_type=analysis_type,
            )

            record = history_service.create_history(
                result=normalized,
                analysis_type=analysis_type,
                source_filename=source_filename,
                source_path=source_path,
                status="completed",
            )

            if not record:
                logger.error(
                    "History service returned no record."
                )
                return None

            analysis_id = record.get("analysis_id")

            logger.info(
                "Analysis saved successfully. "
                "Type=%s ID=%s",
                analysis_type,
                analysis_id,
            )

            return analysis_id

        except Exception:

            logger.exception(
                "Failed to save analysis history. "
                "Type=%s Filename=%s",
                analysis_type,
                source_filename,
            )

            # Persistence errors do not invalidate inference.
            return None


# =========================================================
# SHARED INSTANCE
# =========================================================

history_persistence_service = HistoryPersistenceService()
