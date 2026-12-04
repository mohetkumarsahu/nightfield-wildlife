from datetime import datetime, timezone

from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    Text,
    DateTime,
    JSON,
    Index,
)

from app.database import Base


class DetectionHistory(Base):

    __tablename__ = "detection_history"

    # --------------------------------------------------
    # PRIMARY KEY
    # --------------------------------------------------

    id = Column(
        Integer,
        primary_key=True,
        index=True
    )

    # --------------------------------------------------
    # ANALYSIS IDENTIFICATION
    # --------------------------------------------------

    analysis_id = Column(
        String(64),
        unique=True,
        index=True,
        nullable=False
    )

    analysis_type = Column(
        String(20),
        nullable=False,
        index=True
    )

    source_filename = Column(
        String(255),
        nullable=True
    )

    source_path = Column(
        Text,
        nullable=True
    )

    # --------------------------------------------------
    # PROCESSING STATUS
    # --------------------------------------------------

    status = Column(
        String(30),
        default="completed",
        nullable=False,
        index=True
    )

    error_message = Column(
        Text,
        nullable=True
    )

    # --------------------------------------------------
    # VIDEO METADATA
    # --------------------------------------------------

    fps = Column(
        Float,
        nullable=True
    )

    total_frames = Column(
        Integer,
        nullable=True
    )

    processed_frames = Column(
        Integer,
        nullable=True
    )

    output_frames = Column(
        Integer,
        nullable=True
    )

    width = Column(
        Integer,
        nullable=True
    )

    height = Column(
        Integer,
        nullable=True
    )

    duration_seconds = Column(
        Float,
        nullable=True
    )

    # --------------------------------------------------
    # DETECTION SUMMARY
    # --------------------------------------------------

    total_detections = Column(
        Integer,
        default=0,
        nullable=False
    )

    unique_tracks = Column(
        Integer,
        default=0,
        nullable=False
    )

    species_counts = Column(
        JSON,
        default=dict,
        nullable=False
    )

    # --------------------------------------------------
    # STORED RESULTS
    # --------------------------------------------------

    detections = Column(
        JSON,
        default=list,
        nullable=False
    )

    frame_results = Column(
        JSON,
        default=list,
        nullable=False
    )

    metadata_json = Column(
        JSON,
        default=dict,
        nullable=False
    )

    # --------------------------------------------------
    # OUTPUT ARTIFACTS
    # --------------------------------------------------

    annotated_filename = Column(
        String(255),
        nullable=True
    )

    annotated_path = Column(
        Text,
        nullable=True
    )

    # --------------------------------------------------
    # TIMESTAMPS
    # --------------------------------------------------

    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True
    )

    updated_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False
    )

    # --------------------------------------------------
    # INDEXES
    # --------------------------------------------------

    __table_args__ = (
        Index(
            "idx_history_type_created",
            "analysis_type",
            "created_at"
        ),
    )

    def to_dict(self):

        return {
            "id": self.id,
            "analysis_id": self.analysis_id,
            "analysis_type": self.analysis_type,
            "source_filename": self.source_filename,
            "status": self.status,
            "error_message": self.error_message,

            "video_info": {
                "fps": self.fps,
                "total_frames": self.total_frames,
                "processed_frames": self.processed_frames,
                "output_frames": self.output_frames,
                "width": self.width,
                "height": self.height,
                "duration_seconds": self.duration_seconds,
            },

            "summary": {
                "total_detections": self.total_detections,
                "unique_tracks": self.unique_tracks,
                "species_counts": self.species_counts or {},
            },

            "detections": self.detections or [],
            "frames": self.frame_results or [],
            "metadata": self.metadata_json or {},

            "annotated_video": {
                "filename": self.annotated_filename,
            },

            "created_at": (
                self.created_at.isoformat()
                if self.created_at
                else None
            ),

            "updated_at": (
                self.updated_at.isoformat()
                if self.updated_at
                else None
            ),
        }