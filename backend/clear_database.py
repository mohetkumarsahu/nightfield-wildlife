
import sqlite3
from pathlib import Path

DB_PATH = Path("data/nightfield.db")

if not DB_PATH.exists():
    raise FileNotFoundError(f"Database not found: {DB_PATH}")

tables_to_clear = [
    "animal_feature_samples",
    "animal_observations",
    "animals",
]

conn = sqlite3.connect(str(DB_PATH), timeout=30)

try:
    # Enable foreign-key enforcement.
    conn.execute("PRAGMA foreign_keys = ON")

    # Start one transaction.
    conn.execute("BEGIN")

    existing_tables = {
        row[0]
        for row in conn.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
        """).fetchall()
    }

    # Verify all expected tables exist before deleting anything.
    missing = [
        table for table in tables_to_clear
        if table not in existing_tables
    ]

    if missing:
        raise RuntimeError(
            f"Expected tables missing: {missing}. Nothing cleared."
        )

    # Delete child records before parent records.
    for table in tables_to_clear:
        cursor = conn.execute(f'DELETE FROM "{table}"')
        print(f"Cleared {table}: {cursor.rowcount} rows")

    # Reset animal ID auto-increment numbering.
    conn.execute("""
        DELETE FROM sqlite_sequence
        WHERE name = 'animals'
    """)

    conn.commit()

    print("\nSUCCESS: Re-ID database reset completed.")
    print("Next animal ID should be WF-000001.")

except Exception as exc:
    conn.rollback()
    print("\nRESET FAILED. Transaction rolled back.")
    print("Reason:", exc)
    raise

finally:
    conn.close()