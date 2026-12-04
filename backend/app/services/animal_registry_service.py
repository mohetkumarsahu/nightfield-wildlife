
import sqlite3
import json
import re

from pathlib import Path
from contextlib import contextmanager
from datetime import datetime, timezone

SPECIES_CODES = {
    "elephant": "ELE",
    "wolf": "WF",
    "zebra": "ZEB",
    "buffalo": "BUF",
    "rhino": "RHI",
}
# =========================================================
# DATABASE CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DATA_DIR / "nightfield.db"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


# =========================================================
# ANIMAL REGISTRY SERVICE
# =========================================================

class AnimalRegistryService:

    def __init__(self):
        self.initialize_database()

    # -----------------------------------------------------
    # DATABASE CONNECTION
    # -----------------------------------------------------

    @contextmanager
    def get_connection(self):

        connection = sqlite3.connect(
            str(DB_PATH),
            timeout=30
        )

        connection.row_factory = sqlite3.Row

        try:
            yield connection
            connection.commit()

        except Exception:
            connection.rollback()
            raise

        finally:
            connection.close()

    # -----------------------------------------------------
    # INITIALIZE TABLES
    # -----------------------------------------------------

    def initialize_database(self):

        with self.get_connection() as connection:

            connection.execute("""
                CREATE TABLE IF NOT EXISTS animals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    animal_id TEXT UNIQUE NOT NULL,
                    species TEXT NOT NULL DEFAULT 'unknown',
                    first_seen TEXT NOT NULL,
                    last_seen TEXT NOT NULL,
                    total_sightings INTEGER NOT NULL DEFAULT 0,
                    profile_json TEXT NOT NULL DEFAULT '{}',
                    identity_status TEXT NOT NULL DEFAULT 'provisional',
                    created_at TEXT NOT NULL
                )
            """)

            
            # Add permanent readable IDs without changing internal animal IDs.
            columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(animals)"
                ).fetchall()
            }

            if "display_id" not in columns:
                connection.execute(
                    "ALTER TABLE animals ADD COLUMN display_id TEXT"
                )

            connection.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS
                idx_animals_display_id
                ON animals(display_id)
            """)

            # Backfill existing animals in database ID order.
            existing_animals = connection.execute("""
                SELECT id, species, display_id
                FROM animals
                ORDER BY id ASC
            """).fetchall()

            counters = {}

            for animal in existing_animals:
                species = str(animal["species"] or "unknown").strip().lower()
                prefix = SPECIES_CODES.get(species)

                if not prefix:
                    continue

                if animal["display_id"]:
                    match = re.fullmatch(
                        re.escape(prefix) + r" (\d+)",
                        animal["display_id"]
                    )
                    if match:
                        counters[species] = max(
                            counters.get(species, 0),
                            int(match.group(1))
                        )
                    continue

                counters[species] = counters.get(species, 0) + 1

                display_id = f"{prefix} {counters[species]}"

                connection.execute("""
                    UPDATE animals
                    SET display_id = ?
                    WHERE id = ?
                """, (display_id, animal["id"]))

            print("Permanent display ID migration completed.")

            connection.execute("""
                CREATE TABLE IF NOT EXISTS animal_observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    animal_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    video_history_id INTEGER,
                    track_id TEXT,
                    species TEXT,
                    confidence REAL,
                    bbox_json TEXT,
                    features_json TEXT NOT NULL DEFAULT '{}',
                    observed_at TEXT NOT NULL,
                    frame_number INTEGER,
                    timestamp_seconds REAL,
                    FOREIGN KEY (animal_id)
                        REFERENCES animals(animal_id)
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_animal_observations_animal
                ON animal_observations(animal_id)
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_animal_observations_session
                ON animal_observations(session_id)
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_animal_observations_track
                ON animal_observations(session_id, track_id)
            """)

        print("Animal Registry database initialized.")
        print("Database:", DB_PATH)

    # -----------------------------------------------------
    # CREATE ANIMAL PROFILE
    # -----------------------------------------------------

    @staticmethod
    def generate_display_id(connection, species):
        species = str(species or "unknown").strip().lower()
        prefix = SPECIES_CODES.get(species)

        if prefix is None:
            raise ValueError(
                f"Unsupported species for permanent ID: {species}"
            )

        existing_ids = connection.execute("""
            SELECT display_id
            FROM animals
            WHERE species = ?
              AND display_id IS NOT NULL
        """, (species,)).fetchall()

        numbers = []

        for row in existing_ids:
            value = row["display_id"]

            match = re.fullmatch(
                re.escape(prefix) + r" (\d+)",
                value
            )

            if match:
                numbers.append(int(match.group(1)))

        next_number = max(numbers, default=0) + 1

        return f"{prefix} {next_number}"


    def create_animal(
        self,
        species="unknown",
        profile=None
    ):
        timestamp = utc_now()
        profile = profile or {}

        normalized_species = str(
            species or "unknown"
        ).strip().lower()

        with self.get_connection() as connection:

            # Serialize ID allocation to prevent duplicate numbers.
            connection.execute("BEGIN IMMEDIATE")

            # Generate a readable ID only for configured species.
            display_id = None

            if normalized_species in SPECIES_CODES:
                display_id = self.generate_display_id(
                    connection,
                    normalized_species
                )

            cursor = connection.execute("""
                INSERT INTO animals (
                    animal_id,
                    species,
                    display_id,
                    first_seen,
                    last_seen,
                    total_sightings,
                    profile_json,
                    identity_status,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, 0, ?, 'provisional', ?)
            """, (
                "PENDING",
                normalized_species,
                display_id,
                timestamp,
                timestamp,
                json.dumps(profile, allow_nan=False),
                timestamp
            ))

            numeric_id = cursor.lastrowid
            animal_id = f"WF-{numeric_id:06d}"

            connection.execute("""
                UPDATE animals
                SET animal_id = ?
                WHERE id = ?
            """, (
                animal_id,
                numeric_id
            ))

        # IMPORTANT: Keep returning the internal ID.
        return animal_id
    # -----------------------------------------------------
    # SAVE AN OBSERVATION
    # -----------------------------------------------------

    def record_observation(
        self,
        animal_id,
        session_id,
        track_id=None,
        species="unknown",
        confidence=None,
        bbox=None,
        features=None,
        frame_number=None,
        timestamp_seconds=None,
        video_history_id=None,
        observed_at=None
    ):

        observed_at = observed_at or utc_now()
        features = features or {}

        with self.get_connection() as connection:

            animal = connection.execute("""
                SELECT animal_id
                FROM animals
                WHERE animal_id = ?
            """, (animal_id,)).fetchone()

            if animal is None:
                raise ValueError(
                    f"Animal profile not found: {animal_id}"
                )

            connection.execute("""
                INSERT INTO animal_observations (
                    animal_id,
                    session_id,
                    video_history_id,
                    track_id,
                    species,
                    confidence,
                    bbox_json,
                    features_json,
                    observed_at,
                    frame_number,
                    timestamp_seconds
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                animal_id,
                session_id,
                video_history_id,
                str(track_id) if track_id is not None else None,
                species,
                confidence,
                json.dumps(bbox, allow_nan=False)
                if bbox is not None else None,
                json.dumps(features, allow_nan=False),
                observed_at,
                frame_number,
                timestamp_seconds
            ))

            connection.execute("""
                UPDATE animals
                SET last_seen = ?,
                    total_sightings = total_sightings + 1
                WHERE animal_id = ?
            """, (
                observed_at,
                animal_id
            ))

        return True

    # -----------------------------------------------------
    # REASSIGN TRACK OBSERVATIONS
    # -----------------------------------------------------

    def reassign_track_observations(
        self,
        session_id,
        track_id,
        new_animal_id
    ):
        """
        Reassign observations belonging to one specific track
        in one session.

        Other sessions and other tracks are not modified.

        Existing animal profiles and permanent IDs are preserved.
        """

        session_id = str(session_id)
        track_id = str(track_id)

        with self.get_connection() as connection:

            target = connection.execute("""
                SELECT animal_id
                FROM animals
                WHERE animal_id = ?
            """, (new_animal_id,)).fetchone()

            if target is None:
                raise ValueError(
                    f"Target animal not found: {new_animal_id}"
                )

            old_records = connection.execute("""
                SELECT DISTINCT animal_id
                FROM animal_observations
                WHERE session_id = ?
                  AND track_id = ?
                  AND animal_id != ?
            """, (
                session_id,
                track_id,
                new_animal_id
            )).fetchall()

            old_animal_ids = [
                row["animal_id"]
                for row in old_records
            ]

            cursor = connection.execute("""
                UPDATE animal_observations
                SET animal_id = ?
                WHERE session_id = ?
                  AND track_id = ?
                  AND animal_id != ?
            """, (
                new_animal_id,
                session_id,
                track_id,
                new_animal_id
            ))

            updated_count = cursor.rowcount

            # Recalculate statistics for affected animals.
            for old_animal_id in old_animal_ids:

                stats = connection.execute("""
                    SELECT
                        COUNT(*) AS total,
                        MIN(observed_at) AS first_seen,
                        MAX(observed_at) AS last_seen
                    FROM animal_observations
                    WHERE animal_id = ?
                """, (old_animal_id,)).fetchone()

                if stats["total"] == 0:
                    connection.execute("""
                        UPDATE animals
                        SET total_sightings = 0
                        WHERE animal_id = ?
                    """, (old_animal_id,))

                else:
                    connection.execute("""
                        UPDATE animals
                        SET total_sightings = ?,
                            first_seen = ?,
                            last_seen = ?
                        WHERE animal_id = ?
                    """, (
                        stats["total"],
                        stats["first_seen"],
                        stats["last_seen"],
                        old_animal_id
                    ))

            # Recalculate target statistics.
            target_stats = connection.execute("""
                SELECT
                    COUNT(*) AS total,
                    MIN(observed_at) AS first_seen,
                    MAX(observed_at) AS last_seen
                FROM animal_observations
                WHERE animal_id = ?
            """, (new_animal_id,)).fetchone()

            connection.execute("""
                UPDATE animals
                SET total_sightings = ?,
                    first_seen = COALESCE(first_seen, ?),
                    last_seen = ?
                WHERE animal_id = ?
            """, (
                target_stats["total"],
                target_stats["first_seen"],
                target_stats["last_seen"] or utc_now(),
                new_animal_id
            ))

        return {
            "success": True,
            "session_id": session_id,
            "track_id": track_id,
            "new_animal_id": new_animal_id,
            "updated_observations": updated_count,
            "previous_animal_ids": old_animal_ids
        }

    # -----------------------------------------------------
    # UPDATE EXISTING ANIMAL PROFILE
    # -----------------------------------------------------

    def update_animal_profile(
        self,
        animal_id,
        profile
    ):

        if not isinstance(profile, dict):
            raise ValueError(
                "Profile must be a dictionary."
            )

        profile_json = json.dumps(
            profile,
            allow_nan=False
        )

        with self.get_connection() as connection:

            cursor = connection.execute("""
                UPDATE animals
                SET profile_json = ?
                WHERE animal_id = ?
            """, (
                profile_json,
                animal_id
            ))

            if cursor.rowcount == 0:
                raise ValueError(
                    f"Animal profile not found: {animal_id}"
                )

        return True

    # -----------------------------------------------------
    # GET SINGLE ANIMAL
    # -----------------------------------------------------

    def get_animal(self, animal_id):

        with self.get_connection() as connection:

            animal = connection.execute("""
                SELECT *
                FROM animals
                WHERE animal_id = ?
            """, (animal_id,)).fetchone()

        if animal is None:
            return None

        result = dict(animal)

        try:
            result["profile"] = json.loads(
                result.pop("profile_json", "{}")
            )

        except (json.JSONDecodeError, TypeError):
            result["profile"] = {}

        return result

    # -----------------------------------------------------
    # LIST ANIMALS
    # -----------------------------------------------------

    def get_animals(
        self,
        limit=100,
        offset=0
    ):

        with self.get_connection() as connection:

            records = connection.execute("""
                SELECT *
                FROM animals
                ORDER BY last_seen DESC
                LIMIT ? OFFSET ?
            """, (
                limit,
                offset
            )).fetchall()

        results = []

        for record in records:

            item = dict(record)

            try:
                item["profile"] = json.loads(
                    item.pop("profile_json", "{}")
                )

            except (json.JSONDecodeError, TypeError):
                item["profile"] = {}

            results.append(item)

        return results

    # -----------------------------------------------------
    # GET OBSERVATIONS FOR AN ANIMAL
    # -----------------------------------------------------

    def get_observations(
        self,
        animal_id,
        limit=100,
        offset=0
    ):

        with self.get_connection() as connection:

            records = connection.execute("""
                SELECT *
                FROM animal_observations
                WHERE animal_id = ?
                ORDER BY id DESC
                LIMIT ? OFFSET ?
            """, (
                animal_id,
                limit,
                offset
            )).fetchall()

        results = []

        for record in records:

            item = dict(record)

            for column in (
                "bbox_json",
                "features_json"
            ):

                try:
                    item[column.replace("_json", "")] = (
                        json.loads(
                            item.pop(column) or "{}"
                        )
                    )

                except (json.JSONDecodeError, TypeError):
                    item[column.replace("_json", "")] = {}

            results.append(item)

        return results

    # -----------------------------------------------------
    # ANIMAL REGISTRY STATISTICS
    # -----------------------------------------------------

    def get_statistics(self):

        with self.get_connection() as connection:

            total_animals = connection.execute("""
                SELECT COUNT(*) FROM animals
            """).fetchone()[0]

            total_observations = connection.execute("""
                SELECT COUNT(*) FROM animal_observations
            """).fetchone()[0]

            species_counts = connection.execute("""
                SELECT species, COUNT(*) AS count
                FROM animals
                GROUP BY species
                ORDER BY count DESC
            """).fetchall()

        return {
            "total_animals": total_animals,
            "total_observations": total_observations,
            "species_counts": {
                row["species"]: row["count"]
                for row in species_counts
            }
        }


# =========================================================
# SINGLETON
# =========================================================

animal_registry_service = AnimalRegistryService()
