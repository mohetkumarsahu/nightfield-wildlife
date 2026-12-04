import json
import sqlite3
import math
from pathlib import Path
from datetime import datetime, timezone
from contextlib import closing
from statistics import mean, pstdev
from app.core.storage import DATA_DIR

class AnimalFeatureDatabaseService:
    """
    Persistent storage for wildlife animal feature samples.

    Stores:
        - Full feature extraction JSON
        - Flattened numeric features for aggregation
        - Measurement source and quality
        - Session, video, and track metadata

    Existing database tables are never dropped or replaced.
    """

    def __init__(self, db_path=None):
        self.db_path = Path(
            db_path if db_path is not None else DATA_DIR / "nightfield.db"
        )

        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._initialize_database()

    # ---------------------------------------------------------
    # DATABASE CONNECTION
    # ---------------------------------------------------------

    def _connect(self):
        connection = sqlite3.connect(str(self.db_path), timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def _initialize_database(self):
        with closing(self._connect()) as conn:
            with conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS animal_feature_samples (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,

                        animal_id TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        track_id TEXT NOT NULL,

                        video_history_id INTEGER,
                        species TEXT,
                        confidence REAL,

                        feature_version TEXT,
                        measurement_source TEXT,
                        measurement_quality TEXT,

                        features_json TEXT NOT NULL,
                        numeric_features_json TEXT NOT NULL,

                        frame_number INTEGER,
                        timestamp_seconds REAL,

                        observed_at TEXT NOT NULL,

                        UNIQUE(session_id, track_id, animal_id)
                    )
                """)

                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_feature_samples_animal
                    ON animal_feature_samples(animal_id)
                """)

                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_feature_samples_session
                    ON animal_feature_samples(session_id)
                """)

                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_feature_samples_species
                    ON animal_feature_samples(species)
                """)

                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_feature_samples_observed_at
                    ON animal_feature_samples(observed_at)
                """)

    # ---------------------------------------------------------
    # FEATURE NORMALIZATION
    # ---------------------------------------------------------

    @staticmethod
    def _is_number(value):
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )

    @classmethod
    def flatten_numeric_features(cls, feature_result):
        """
        Convert nested numeric features into a flat dictionary.

        Example:
            morphology.body.width -> body_width
            morphology.head.area -> head_area
            ratios.body_aspect_ratio -> body_aspect_ratio

        Non-numeric values and coordinates are excluded.
        """

        flattened = {}

        morphology = feature_result.get("morphology", {})

        if isinstance(morphology, dict):
            for region_name, region_data in morphology.items():

                if not isinstance(region_data, dict):
                    continue

                for feature_name, value in region_data.items():

                    if cls._is_number(value):
                        key = f"{region_name}_{feature_name}"
                        flattened[key] = float(value)

        ratios = feature_result.get("ratios", {})

        if isinstance(ratios, dict):
            for feature_name, value in ratios.items():

                if cls._is_number(value):
                    flattened[feature_name] = float(value)

        # Whole-animal silhouette measurements are stored separately
        # from anatomical morphology.
        silhouette = feature_result.get("silhouette", {})

        if isinstance(silhouette, dict):
            for feature_name, value in silhouette.items():

                if cls._is_number(value):
                    flattened[
                        f"silhouette_{feature_name}"
                    ] = float(value)

        thermal = feature_result.get("thermal", {})

        if isinstance(thermal, dict):

            whole_animal = thermal.get("whole_animal", {})

            if isinstance(whole_animal, dict):
                for feature_name, value in whole_animal.items():

                    if cls._is_number(value):
                        flattened[f"thermal_{feature_name}"] = float(value)

            regions = thermal.get("regions", {})

            if isinstance(regions, dict):
                for region_name, region_data in regions.items():

                    if not isinstance(region_data, dict):
                        continue

                    for feature_name, value in region_data.items():

                        if cls._is_number(value):
                            flattened[
                                f"thermal_{region_name}_{feature_name}"
                            ] = float(value)

        return flattened

    @staticmethod
    def _safe_json(value):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)

    # ---------------------------------------------------------
    # SAVE FEATURE SAMPLE
    # ---------------------------------------------------------

    def save_sample(
        self,
        animal_id,
        session_id,
        track_id,
        species=None,
        confidence=None,
        feature_result=None,
        video_history_id=None,
        frame_number=None,
        timestamp_seconds=None,
    ):
        """
        Persist one feature sample for a unique animal track.

        Duplicate calls for the same session + track + animal update
        the existing sample instead of creating duplicate rows.
        """

        feature_result = feature_result or {}

        numeric_features = self.flatten_numeric_features(feature_result)

        feature_version = feature_result.get("feature_version")
        measurement_source = feature_result.get("measurement_source")
        measurement_quality = feature_result.get("measurement_quality")

        observed_at = datetime.now(timezone.utc).isoformat()

        full_json = self._safe_json(feature_result)
        numeric_json = self._safe_json(numeric_features)

        with closing(self._connect()) as conn:
            with conn:

                conn.execute("""
                    INSERT INTO animal_feature_samples (
                        animal_id,
                        session_id,
                        track_id,
                        video_history_id,
                        species,
                        confidence,
                        feature_version,
                        measurement_source,
                        measurement_quality,
                        features_json,
                        numeric_features_json,
                        frame_number,
                        timestamp_seconds,
                        observed_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)

                    ON CONFLICT(session_id, track_id, animal_id)
                    DO UPDATE SET
                        video_history_id = excluded.video_history_id,
                        species = excluded.species,
                        confidence = excluded.confidence,
                        feature_version = excluded.feature_version,
                        measurement_source = excluded.measurement_source,
                        measurement_quality = excluded.measurement_quality,
                        features_json = excluded.features_json,
                        numeric_features_json = excluded.numeric_features_json,
                        frame_number = excluded.frame_number,
                        timestamp_seconds = excluded.timestamp_seconds,
                        observed_at = excluded.observed_at
                """, (
                    str(animal_id),
                    str(session_id),
                    str(track_id),
                    video_history_id,
                    species,
                    confidence,
                    feature_version,
                    measurement_source,
                    measurement_quality,
                    full_json,
                    numeric_json,
                    frame_number,
                    timestamp_seconds,
                    observed_at,
                ))

                row = conn.execute("""
                    SELECT id
                    FROM animal_feature_samples
                    WHERE animal_id = ?
                      AND session_id = ?
                      AND track_id = ?
                """, (
                    str(animal_id),
                    str(session_id),
                    str(track_id),
                )).fetchone()

                sample_id = row["id"] if row else None

        return {
            "success": True,
            "sample_id": sample_id,
            "animal_id": animal_id,
            "session_id": session_id,
            "track_id": track_id,
            "numeric_feature_count": len(numeric_features),
            "measurement_quality": measurement_quality,
            "measurement_source": measurement_source,
        }

    # ---------------------------------------------------------
    # GET SAMPLE(S)
    # ---------------------------------------------------------

    def get_samples(
        self,
        animal_id,
        limit=100,
        include_full_features=True,
    ):
        limit = max(1, min(int(limit), 1000))

        with closing(self._connect()) as conn:
            rows = conn.execute("""
                SELECT *
                FROM animal_feature_samples
                WHERE animal_id = ?
                ORDER BY observed_at DESC
                LIMIT ?
            """, (str(animal_id), limit)).fetchall()

        results = []

        for row in rows:

            item = dict(row)

            item["numeric_features"] = json.loads(
                item.pop("numeric_features_json") or "{}"
            )

            if include_full_features:
                item["features"] = json.loads(
                    item.pop("features_json") or "{}"
                )
            else:
                item.pop("features_json", None)

            results.append(item)

        return results

    def get_sample_by_id(self, sample_id):

        with closing(self._connect()) as conn:
            row = conn.execute("""
                SELECT *
                FROM animal_feature_samples
                WHERE id = ?
            """, (sample_id,)).fetchone()

        if not row:
            return None

        result = dict(row)

        result["features"] = json.loads(
            result.pop("features_json") or "{}"
        )

        result["numeric_features"] = json.loads(
            result.pop("numeric_features_json") or "{}"
        )

        return result

    # ---------------------------------------------------------
    # AGGREGATE PROFILE
    # ---------------------------------------------------------

    def get_aggregated_profile(
        self,
        animal_id,
        min_quality_samples=1,
    ):
        """
        Build an aggregated numeric feature profile from all samples.

        Approximate feature extraction results are retained and included.
        The profile exposes quality/source counts so consumers can
        evaluate reliability before using the data for ReID.
        """

        samples = self.get_samples(
            animal_id=animal_id,
            limit=1000,
            include_full_features=False,
        )

        if not samples:
            return {
                "animal_id": animal_id,
                "sample_count": 0,
                "feature_profile": {},
                "quality_counts": {},
                "measurement_source_counts": {},
            }

        feature_values = {}
        quality_counts = {}
        source_counts = {}
        versions = set()

        for sample in samples:

            numeric_features = sample.get("numeric_features", {})

            quality = sample.get("measurement_quality") or "unknown"
            source = sample.get("measurement_source") or "unknown"
            version = sample.get("feature_version")

            quality_counts[quality] = quality_counts.get(quality, 0) + 1
            source_counts[source] = source_counts.get(source, 0) + 1

            if version:
                versions.add(version)

            for feature_name, value in numeric_features.items():

                if not self._is_number(value):
                    continue

                feature_values.setdefault(feature_name, []).append(float(value))

        feature_profile = {}

        for feature_name, values in feature_values.items():

            if not values:
                continue

            feature_profile[feature_name] = {
                "mean": mean(values),
                "min": min(values),
                "max": max(values),
                "std": pstdev(values) if len(values) > 1 else 0.0,
                "sample_count": len(values),
            }

        # Mean-only numeric profile for compatibility with ReID.
        numeric_mean_profile = {
            feature_name: values["mean"]
            for feature_name, values in feature_profile.items()
        }

        return {
            "animal_id": animal_id,
            "sample_count": len(samples),
            "min_quality_samples": min_quality_samples,
            "feature_profile": feature_profile,
            "numeric_mean_profile": numeric_mean_profile,
            "quality_counts": quality_counts,
            "measurement_source_counts": source_counts,
            "feature_versions": sorted(versions),
            "first_sample": samples[-1]["observed_at"],
            "last_sample": samples[0]["observed_at"],
        }

    # ---------------------------------------------------------
    # STATISTICS
    # ---------------------------------------------------------

    def get_statistics(self):

        with closing(self._connect()) as conn:

            total_samples = conn.execute("""
                SELECT COUNT(*) AS total
                FROM animal_feature_samples
            """).fetchone()["total"]

            total_animals = conn.execute("""
                SELECT COUNT(DISTINCT animal_id) AS total
                FROM animal_feature_samples
            """).fetchone()["total"]

            total_sessions = conn.execute("""
                SELECT COUNT(DISTINCT session_id) AS total
                FROM animal_feature_samples
            """).fetchone()["total"]

            species_rows = conn.execute("""
                SELECT species, COUNT(*) AS total
                FROM animal_feature_samples
                GROUP BY species
            """).fetchall()

            quality_rows = conn.execute("""
                SELECT measurement_quality, COUNT(*) AS total
                FROM animal_feature_samples
                GROUP BY measurement_quality
            """).fetchall()

        return {
            "total_feature_samples": total_samples,
            "animals_with_features": total_animals,
            "sessions_with_features": total_sessions,
            "species_counts": {
                row["species"] or "unknown": row["total"]
                for row in species_rows
            },
            "quality_counts": {
                row["measurement_quality"] or "unknown": row["total"]
                for row in quality_rows
            },
        }

    # ---------------------------------------------------------
    # DELETE SAMPLES FOR ANIMAL
    # ---------------------------------------------------------

    def delete_animal_feature_samples(self, animal_id):

        with closing(self._connect()) as conn:
            with conn:

                cursor = conn.execute("""
                    DELETE FROM animal_feature_samples
                    WHERE animal_id = ?
                """, (str(animal_id),))

                deleted_count = cursor.rowcount

        return {
            "success": True,
            "animal_id": animal_id,
            "deleted_samples": deleted_count,
        }


# -------------------------------------------------------------
# SINGLETON
# -------------------------------------------------------------

animal_feature_database_service = AnimalFeatureDatabaseService()
