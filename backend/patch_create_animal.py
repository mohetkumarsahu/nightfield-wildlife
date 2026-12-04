from pathlib import Path
from datetime import datetime
import shutil
import re

file_path = Path("app/services/animal_registry_service.py")
db_path = Path("data/nightfield.db")

source = file_path.read_text(encoding="utf-8")

# 1. Back up source and database
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

backup_file = file_path.with_name(
    f"animal_registry_service_backup_{timestamp}.py"
)
shutil.copy2(file_path, backup_file)

if db_path.exists():
    backup_db = db_path.with_name(
        f"nightfield_backup_{timestamp}.db"
    )
    shutil.copy2(db_path, backup_db)

print("Backups created.")

# 2. Ensure re is imported
if not re.search(r"^import re\s*$", source, re.MULTILINE):
    source = source.replace(
        "import json",
        "import json\nimport re",
        1
    )

# 3. Locate existing create_animal method
start = source.find("    def create_animal(")

if start == -1:
    raise RuntimeError("create_animal() was not found.")

end = source.find("\n    # ", start)

if end == -1:
    raise RuntimeError("Could not locate the end of create_animal().")

# 4. Replace create_animal safely
new_method = '''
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
'''

source = source[:start] + new_method.rstrip() + source[end:]

# 5. Validate before saving
compile(source, str(file_path), "exec")

file_path.write_text(source, encoding="utf-8")

print("SUCCESS: create_animal() updated.")
print("Internal animal_id remains unchanged.")
print("Permanent display_id is now generated for new animals.")
