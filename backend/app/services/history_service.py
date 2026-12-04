import uuid
from pathlib import Path

from sqlalchemy import desc, func

from app.database import SessionLocal
from app.models.history import DetectionHistory


class HistoryService:

    # ==================================================
    # CREATE HISTORY RECORD
    # ==================================================

    def create_history(
        self,
        result: dict,
        analysis_type: str,
        source_filename: str = None,
        source_path: str = None,
        status: str = "completed",
        error_message: str = None,
    ):

        analysis_id = uuid.uuid4().hex

        video_info = result.get("video_info", {}) or {}
        summary = result.get("summary", {}) or {}

        detections = result.get("detections", []) or []
        frames = result.get("frames", []) or []

        # --------------------------------------------------
        # DETECTION COUNT
        # --------------------------------------------------

        if frames:
            total_detections = sum(
                len(frame.get("detections", []) or [])
                for frame in frames
            )
        else:
            total_detections = len(detections)

        # --------------------------------------------------
        # SPECIES COUNT NORMALIZATION
        # --------------------------------------------------

        species_counts = summary.get(
            "species_counts",
            summary.get("species_track_counts", {})
        ) or {}

        # --------------------------------------------------
        # TRACK COUNT
        # --------------------------------------------------

        unique_tracks = summary.get("unique_tracks", 0)

        # --------------------------------------------------
        # ANNOTATED VIDEO
        # --------------------------------------------------

        annotated_video = result.get(
            "annotated_video",
            {}
        ) or {}

        annotated_filename = annotated_video.get("filename")

        annotated_path = result.get("annotated_path")

        # --------------------------------------------------
        # OTHER METADATA
        # --------------------------------------------------

        metadata = {
            key: value
            for key, value in result.items()
            if key not in {
                "video_info",
                "summary",
                "detections",
                "frames",
                "annotated_video",
            }
        }

        # --------------------------------------------------
        # DATABASE RECORD
        # --------------------------------------------------

        record = DetectionHistory(
            analysis_id=analysis_id,
            analysis_type=analysis_type,
            source_filename=source_filename,
            source_path=source_path,
            status=status,
            error_message=error_message,

            fps=video_info.get("fps"),
            total_frames=video_info.get("total_frames"),
            processed_frames=video_info.get("processed_frames"),
            output_frames=video_info.get("output_frames"),
            width=video_info.get("width"),
            height=video_info.get("height"),
            duration_seconds=video_info.get(
                "duration_seconds"
            ),

            total_detections=total_detections,
            unique_tracks=unique_tracks,
            species_counts=species_counts,

            detections=detections,
            frame_results=frames,
            metadata_json=metadata,

            annotated_filename=annotated_filename,
            annotated_path=annotated_path,
        )

        # --------------------------------------------------
        # SAVE
        # --------------------------------------------------

        db = SessionLocal()

        try:
            db.add(record)
            db.commit()
            db.refresh(record)

            return record.to_dict()

        except Exception:
            db.rollback()
            raise

        finally:
            db.close()

    # ==================================================
    # GET ONE RECORD
    # ==================================================

    def get_history(self, analysis_id: str):

        db = SessionLocal()

        try:
            record = (
                db.query(DetectionHistory)
                .filter(
                    DetectionHistory.analysis_id == analysis_id
                )
                .first()
            )

            if not record:
                return None

            return record.to_dict()

        finally:
            db.close()

    # ==================================================
    # LIST HISTORY
    # ==================================================

    def list_history(
        self,
        page: int = 1,
        page_size: int = 20,
        analysis_type: str = None,
        status: str = None,
    ):

        page = max(page, 1)
        page_size = min(max(page_size, 1), 100)

        db = SessionLocal()

        try:
            query = db.query(DetectionHistory)

            if analysis_type:
                query = query.filter(
                    DetectionHistory.analysis_type == analysis_type
                )

            if status:
                query = query.filter(
                    DetectionHistory.status == status
                )

            total = query.count()

            records = (
                query
                .order_by(desc(DetectionHistory.created_at))
                .offset((page - 1) * page_size)
                .limit(page_size)
                .all()
            )

            return {
                "items": [
                    record.to_dict()
                    for record in records
                ],
                "pagination": {
                    "page": page,
                    "page_size": page_size,
                    "total": total,
                    "total_pages": (
                        (total + page_size - 1) // page_size
                    ),
                },
            }

        finally:
            db.close()

    # ==================================================
    # DELETE RECORD
    # ==================================================

    def delete_history(self, analysis_id: str):

        db = SessionLocal()

        try:
            record = (
                db.query(DetectionHistory)
                .filter(
                    DetectionHistory.analysis_id == analysis_id
                )
                .first()
            )

            if not record:
                return False

            db.delete(record)
            db.commit()

            return True

        except Exception:
            db.rollback()
            raise

        finally:
            db.close()

    # ==================================================
    # DASHBOARD STATISTICS
    # ==================================================

    def get_statistics(self):

        db = SessionLocal()

        try:
            total_analyses = (
                db.query(DetectionHistory)
                .count()
            )

            total_images = (
                db.query(DetectionHistory)
                .filter(
                    DetectionHistory.analysis_type == "image"
                )
                .count()
            )

            total_videos = (
                db.query(DetectionHistory)
                .filter(
                    DetectionHistory.analysis_type == "video"
                )
                .count()
            )

            total_detections = (
                db.query(
                    func.sum(
                        DetectionHistory.total_detections
                    )
                ).scalar() or 0
            )

            total_tracks = (
                db.query(
                    func.sum(
                        DetectionHistory.unique_tracks
                    )
                ).scalar() or 0
            )

            records = (
                db.query(DetectionHistory.species_counts)
                .all()
            )

            species_totals = {}

            for row in records:
                species_data = row[0] or {}

                for species, count in species_data.items():
                    species_totals[species] = (
                        species_totals.get(species, 0) + count
                    )

            return {
                "total_analyses": total_analyses,
                "total_images": total_images,
                "total_videos": total_videos,
                "total_detections": int(total_detections),
                "total_tracks": int(total_tracks),
                "species_counts": species_totals,
            }

        finally:
            db.close()


# ======================================================
# GLOBAL SERVICE INSTANCE
# ======================================================

history_service = HistoryService()