import sqlite3
import hashlib
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
PRODUCTION_DB = ROOT / "data" / "nightfield.db"

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

if not PRODUCTION_DB.exists():
    raise FileNotFoundError(PRODUCTION_DB)

before_hash = sha256(PRODUCTION_DB)

# Create an isolated database copy.
test_db = ROOT / "data" / (
    "reentry_validation_" +
    datetime.now().strftime("%Y%m%d_%H%M%S") + ".db"
)

source = sqlite3.connect(
    f"file:{PRODUCTION_DB.as_posix()}?mode=ro",
    uri=True
)
destination = sqlite3.connect(str(test_db))
source.backup(destination)
destination.close()
source.close()

print("Test database:", test_db)

# Redirect registry initialization to the test database.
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

registry = registry_module.animal_registry_service
service = AnimalReIDService()
service.registry = registry

# Select a previously verified elephant identity.
TARGET_ID = "WF-000013"

animals = registry.get_animals(limit=10000, offset=0)
target = next(
    (a for a in animals if a.get("animal_id") == TARGET_ID),
    None
)

if target is None:
    raise RuntimeError(f"Identity not found: {TARGET_ID}")

profile = target.get("profile") or {}
features = profile.get("features") or {}
embedding = features.get("appearance_embedding")

if embedding is None:
    raise RuntimeError("Target identity has no appearance embedding.")

test_features = {
    "appearance_embedding": embedding,
    "feature_version": 2
}

def animal_count():
    conn = sqlite3.connect(
        f"file:{test_db.as_posix()}?mode=ro",
        uri=True
    )
    try:
        return conn.execute(
            "SELECT COUNT(*) FROM animals"
        ).fetchone()[0]
    finally:
        conn.close()

count_before = animal_count()

print("\nExisting target:", TARGET_ID)
print("Animals before test:", count_before)

# SESSION 1: elephant enters the camera.
print("\n--- SESSION 1: FIRST ENTRY ---")

first = service.register_track(
    session_id="reentry_test_session_1",
    track_id="track_A",
    species="elephant",
    confidence=0.95,
    features=test_features,
    frame_number=10,
    timestamp_seconds=1.0,
    allow_new_identity=False
)

print("First result:", first)

# Elephant leaves. Temporary session mapping is cleared.
service.end_session("reentry_test_session_1")

# SESSION 2: same elephant returns with a different tracker ID.
print("\n--- SESSION 2: RE-ENTRY ---")

second = service.register_track(
    session_id="reentry_test_session_2",
    track_id="track_B",
    species="elephant",
    confidence=0.95,
    features=test_features,
    frame_number=20,
    timestamp_seconds=2.0,
    allow_new_identity=False
)

print("Second result:", second)

service.end_session("reentry_test_session_2")

count_after = animal_count()

print("\n--- VALIDATION ---")
print("Expected identity:", TARGET_ID)
print("First session identity:", first.get("animal_id"))
print("Second session identity:", second.get("animal_id"))
print("First status:", first.get("identity_status"))
print("Second status:", second.get("identity_status"))
print("Animals before:", count_before)
print("Animals after:", count_after)

same_identity = (
    first.get("animal_id") == TARGET_ID
    and second.get("animal_id") == TARGET_ID
)

no_duplicate = count_before == count_after

print("\nSAME ID ACROSS SESSIONS:", same_identity)
print("NO NEW ANIMAL CREATED:", no_duplicate)

if same_identity and no_duplicate:
    print("RESULT: CROSS-SESSION RE-ENTRY TEST PASSED")
else:
    print("RESULT: TEST NEEDS INVESTIGATION")

after_hash = sha256(PRODUCTION_DB)

print(
    "PRODUCTION DATABASE:",
    "UNCHANGED" if before_hash == after_hash else "HASH CHANGED - INVESTIGATE"
)
