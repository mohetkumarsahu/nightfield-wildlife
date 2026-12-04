import sqlite3
import sys
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PRODUCTION_DB = ROOT / "data" / "nightfield.db"
test_db = ROOT / "data" / (
    "collision_validation_" +
    datetime.now().strftime("%Y%m%d_%H%M%S") + ".db"
)

# Copy production database into an isolated test database.
source = sqlite3.connect(
    f"file:{PRODUCTION_DB.as_posix()}?mode=ro",
    uri=True
)
destination = sqlite3.connect(str(test_db))
source.backup(destination)
destination.close()
source.close()

print("Isolated test database:", test_db)

# Redirect registry connections to the isolated copy.
original_connect = sqlite3.connect

def redirected_connect(database, *args, **kwargs):
    try:
        if Path(str(database)).resolve() == PRODUCTION_DB.resolve():
            database = str(test_db)
    except (TypeError, OSError):
        pass
    return original_connect(database, *args, **kwargs)

sqlite3.connect = redirected_connect

try:
    import app.services.animal_registry_service as registry_module
    registry_module.DB_PATH = test_db
finally:
    sqlite3.connect = original_connect

from app.services.animal_reid_service import AnimalReIDService

service = AnimalReIDService()
service.registry = registry_module.animal_registry_service

TARGET_ID = "WF-000013"

animals = service.registry.get_animals(limit=10000, offset=0)
target = next(
    (a for a in animals if a.get("animal_id") == TARGET_ID),
    None
)

if target is None:
    raise RuntimeError("Target elephant identity not found.")

embedding = (
    target.get("profile", {})
    .get("features", {})
    .get("appearance_embedding")
)

if embedding is None:
    raise RuntimeError("Target elephant has no appearance embedding.")

features = {
    "appearance_embedding": embedding,
    "feature_version": 2
}

print("\n--- SIMULTANEOUS ELEPHANT TEST ---")

# Elephant A is matched first.
elephant_a = service.register_track(
    session_id="collision_test",
    track_id="elephant_A",
    species="elephant",
    confidence=0.95,
    features=features,
    frame_number=100,
    timestamp_seconds=10.0,
    allow_new_identity=False
)

print("\nElephant A:", elephant_a)

if elephant_a.get("animal_id") != TARGET_ID:
    raise RuntimeError(
        "Elephant A did not match the expected identity. "
        "Stopping collision test."
    )

# Elephant B is simultaneously visible.
# It must not reuse Elephant A's permanent identity.
elephant_b = service.register_track(
    session_id="collision_test",
    track_id="elephant_B",
    species="elephant",
    confidence=0.95,
    features=features,
    frame_number=100,
    timestamp_seconds=10.0,
    forbidden_animal_ids=[TARGET_ID],
    allow_new_identity=False
)

print("\nElephant B:", elephant_b)

a_id = elephant_a.get("animal_id")
b_id = elephant_b.get("animal_id")

print("\n--- COLLISION VALIDATION ---")
print("Elephant A ID:", a_id)
print("Elephant B ID:", b_id)
print("Elephant B status:", elephant_b.get("identity_status"))

collision_prevented = (
    a_id == TARGET_ID
    and b_id != TARGET_ID
)

print("\nSAME PERMANENT ID PREVENTED:", collision_prevented)

if collision_prevented:
    print("RESULT: SIMULTANEOUS ID COLLISION TEST PASSED")
else:
    print("RESULT: COLLISION TEST FAILED - INVESTIGATION REQUIRED")

service.end_session("collision_test")
