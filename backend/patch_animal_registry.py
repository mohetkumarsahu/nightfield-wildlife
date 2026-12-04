from pathlib import Path
from datetime import datetime
import re
import shutil

file_path = Path("app/services/animal_registry_service.py")
db_path = Path("data/nightfield.db")

if not file_path.exists():
    raise FileNotFoundError(f"File not found: {file_path}")

# --------------------------------------------------
# 1. BACKUPS
# --------------------------------------------------

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

backup_file = file_path.with_name(
    file_path.stem + f"_backup_{timestamp}.py"
)
shutil.copy2(file_path, backup_file)

if db_path.exists():
    backup_db = db_path.with_name(
        db_path.stem + f"_backup_{timestamp}.db"
    )
    shutil.copy2(db_path, backup_db)
    print(f"Database backup: {backup_db}")

print(f"Python backup: {backup_file}")

source = file_path.read_text(encoding="utf-8")

# --------------------------------------------------
# 2. ADD SPECIES PREFIX CONFIGURATION
# --------------------------------------------------

prefix_config = '''

SPECIES_CODES = {
    "elephant": "ELE",
    "wolf": "WF",
    "zebra": "ZEB",
    "buffalo": "BUF",
    "rhino": "RHI",
}

'''

if "SPECIES_CODES = {" not in source:
    db_path_marker = "DB_PATH ="

    if db_path_marker not in source:
        raise RuntimeError("Could not find DB_PATH configuration.")

    source = source.replace(
        db_path_marker,
        prefix_config + db_path_marker,
        1
    )
    print("Added species prefix configuration.")
else:
    print("Species prefix configuration already exists.")

# --------------------------------------------------
# 3. ADD DATABASE MIGRATION AND BACKFILL
# --------------------------------------------------

migration_code = '''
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
                        re.escape(prefix) + r" (\\d+)",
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
'''

if "idx_animals_display_id" not in source:
    # Insert immediately before the animal_observations table creation.
    observation_marker = "CREATE TABLE IF NOT EXISTS animal_observations"

    position = source.find(observation_marker)

    if position == -1:
        raise RuntimeError(
            "Could not find animal_observations table creation. "
            "No migration was inserted. Check initialize_database()."
        )

    # Find the start of the connection.execute call containing that table.
    insert_position = source.rfind("connection.execute", 0, position)

    if insert_position == -1:
        raise RuntimeError("Could not locate the observations SQL statement.")

    source = (
        source[:insert_position]
        + migration_code
        + "\n            "
        + source[insert_position:]
    )

    print("Added database migration and existing-record backfill.")
else:
    print("Database migration already exists.")

# --------------------------------------------------
# 4. ADD PERMANENT ID GENERATION METHOD
# --------------------------------------------------

method_code = '''    @staticmethod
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
                re.escape(prefix) + r" (\\d+)",
                value
            )

            if match:
                numbers.append(int(match.group(1)))

        next_number = max(numbers, default=0) + 1

        return f"{prefix} {next_number}"

'''

if "def generate_display_id(" not in source:
    create_marker = "    def create_animal("

    if create_marker not in source:
        raise RuntimeError(
            "Could not find create_animal(). Method was not inserted."
        )

    source = source.replace(
        create_marker,
        method_code + create_marker,
        1
    )
    print("Added generate_display_id() method.")
else:
    print("generate_display_id() already exists.")

# --------------------------------------------------
# 5. SAVE AND CHECK PYTHON SYNTAX
# --------------------------------------------------

file_path.write_text(source, encoding="utf-8")

compile(source, str(file_path), "exec")

print("\nSUCCESS: File updated and Python syntax is valid.")
print("Existing internal animal IDs have not been changed.")
print("Next: integrate display_id allocation into create_animal().")
