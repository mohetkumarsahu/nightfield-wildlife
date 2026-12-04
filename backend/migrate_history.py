
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "data" / "nightfield.db"

# Columns expected by the current HistoryService.
REQUIRED_COLUMNS = {
    "original_filename": "TEXT NOT NULL DEFAULT ''",
    "output_filename": "TEXT",
    "created_at": "TEXT",
    "fps": "REAL",
    "total_frames": "INTEGER",
    "processed_frames": "INTEGER",
    "width": "INTEGER",
    "height": "INTEGER",
    "duration_seconds": "REAL",
    "unique_tracks": "INTEGER DEFAULT 0",
    "species_track_counts": "TEXT NOT NULL DEFAULT '{}'",
    "total_detections": "INTEGER DEFAULT 0",
    "status": "TEXT NOT NULL DEFAULT 'completed'"
}

def migrate_database():
    if not DB_PATH.exists():
        print("Database not found:", DB_PATH)
        return

    connection = sqlite3.connect(DB_PATH)

    try:
        cursor = connection.cursor()

        # Check whether the history table exists.
        cursor.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type='table' AND name='video_history'
        """)

        if cursor.fetchone() is None:
            print("video_history table does not exist.")
            return

        # Read existing columns.
        cursor.execute("PRAGMA table_info(video_history)")
        existing_columns = {
            column[1] for column in cursor.fetchall()
        }

        print("Existing columns:", existing_columns)

        # Add only missing columns.
        for column_name, column_type in REQUIRED_COLUMNS.items():
            if column_name not in existing_columns:
                cursor.execute(
                    f"ALTER TABLE video_history ADD COLUMN "
                    f"{column_name} {column_type}"
                )

                print("Added column:", column_name)

        # Fill missing timestamps for older records.
        cursor.execute("""
            UPDATE video_history
            SET created_at = CURRENT_TIMESTAMP
            WHERE created_at IS NULL
        """)

        connection.commit()

        cursor.execute("PRAGMA table_info(video_history)")
        updated_columns = [
            column[1] for column in cursor.fetchall()
        ]

        print("\nMigration successful!")
        print("Updated columns:", updated_columns)

        cursor.execute("SELECT COUNT(*) FROM video_history")
        print("Existing history records:", cursor.fetchone()[0])

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


if __name__ == "__main__":
    migrate_database()
