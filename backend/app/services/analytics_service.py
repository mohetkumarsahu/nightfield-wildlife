import json
from collections import Counter

from app.services.history_service import history_service


class AnalyticsService:

    def _get_all_records(self):
        records = []
        offset = 0
        batch_size = 500

        while True:
            batch = history_service.get_history(
                limit=batch_size,
                offset=offset
            )

            # Support either a list or a wrapped response
            if isinstance(batch, dict):
                batch = batch.get("records", [])

            if not batch:
                break

            records.extend(batch)

            if len(batch) < batch_size:
                break

            offset += batch_size

        return records

    def get_dashboard_analytics(self):

        records = self._get_all_records()

        species_counts = Counter()
        total_tracks = 0
        total_detections = 0
        total_duration = 0.0
        total_processed_frames = 0
        valid_duration_count = 0

        for record in records:

            if not isinstance(record, dict):
                continue

            total_tracks += int(record.get("unique_tracks", 0) or 0)

            total_detections += int(
                record.get("total_detections", 0) or 0
            )

            total_processed_frames += int(
                record.get("processed_frames", 0) or 0
            )

            duration = record.get("duration_seconds")

            if duration is not None:
                total_duration += float(duration or 0)
                valid_duration_count += 1

            species_data = record.get("species_track_counts", {})

            # SQLite JSON may be returned as a serialized string
            if isinstance(species_data, str):
                try:
                    species_data = json.loads(species_data)
                except (json.JSONDecodeError, TypeError):
                    species_data = {}

            if isinstance(species_data, dict):
                for species, count in species_data.items():
                    species_counts[species] += int(count or 0)

        average_duration = (
            round(total_duration / valid_duration_count, 2)
            if valid_duration_count else 0
        )

        recent_activity = sorted(
            [
                record for record in records
                if isinstance(record, dict)
            ],
            key=lambda r: r.get("created_at", ""),
            reverse=True
        )[:10]

        return {
            "overview": {
                "total_videos": len(records),
                "total_animals_tracked": total_tracks,
                "total_detections": total_detections,
                "total_processed_frames": total_processed_frames,
                "average_video_duration_seconds": average_duration
            },
            "species_distribution": dict(species_counts),
            "recent_activity": recent_activity
        }


analytics_service = AnalyticsService()