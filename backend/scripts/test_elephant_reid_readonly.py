import sys
import json
import sqlite3
import hashlib
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "nightfield.db"
MODEL = ROOT / "models" / "wildlife" / "best_run1.pt"

# Usage: python scripts/test_elephant_reid_readonly.py "VIDEO_PATH"
if len(sys.argv) < 2:
    raise SystemExit(
        'Usage: python scripts/test_elephant_reid_readonly.py "FULL_VIDEO_PATH"'
    )

VIDEO = Path(sys.argv[1]).expanduser().resolve()

FRAME_INTERVAL = 3
MAX_FRAMES = 900
MIN_EMBEDDINGS = 3
MAX_EMBEDDINGS_PER_TRACK = 30


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


if not DB.is_file():
    raise FileNotFoundError(f"Database not found: {DB}")

if not MODEL.is_file():
    raise FileNotFoundError(f"Model not found: {MODEL}")

if not VIDEO.is_file():
    raise FileNotFoundError(f"Video not found: {VIDEO}")

print("=" * 65)
print("NIGHTFIELD - READ-ONLY ELEPHANT RE-ID VALIDATION")
print("=" * 65)

production_hash_before = sha256(DB)

# Create a consistent SQLite backup. All test reads use this copy.
test_db = ROOT / "data" / (
    "nightfield_readonly_test_" +
    datetime.now().strftime("%Y%m%d_%H%M%S") + ".db"
)

source = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
destination = sqlite3.connect(str(test_db))
source.backup(destination)
destination.close()
source.close()

print("Test database:", test_db.name)

# Redirect registry initialization to the test copy, never production.
original_connect = sqlite3.connect

def redirected_connect(database, *args, **kwargs):
    try:
        if Path(str(database)).resolve() == DB.resolve():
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
from app.services.vision_pipeline import WildlifeVisionPipeline


class ReadOnlyRegistry:
    """Only reads animal profiles from the isolated test database."""

    def get_animals(self, limit=10000, offset=0):
        uri = f"file:{test_db.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)

        try:
            rows = conn.execute(
                """
                SELECT animal_id, species, profile_json, display_id
                FROM animals
                ORDER BY id
                LIMIT ? OFFSET ?
                """,
                (limit, offset)
            ).fetchall()
        finally:
            conn.close()

        animals = []
        for animal_id, species, profile_json, display_id in rows:
            try:
                profile = json.loads(profile_json or "{}")
            except (TypeError, json.JSONDecodeError):
                profile = {}

            animals.append({
                "animal_id": animal_id,
                "species": species,
                "profile": profile,
                "display_id": display_id
            })

        return animals


service = AnimalReIDService()
service.registry = ReadOnlyRegistry()

# Check how many existing elephant identities are available.
existing = service.registry.get_animals()
elephants = [
    animal for animal in existing
    if str(animal.get("species", "")).lower() == "elephant"
]

print("Existing animal records:", len(existing))
print("Existing elephant identities:", len(elephants))

for animal in elephants:
    print("  ", animal["animal_id"], animal.get("display_id", ""))

if not elephants:
    raise RuntimeError("No existing elephant profiles found in test database.")

print("\nLoading detection and tracking pipeline...")
pipeline = WildlifeVisionPipeline()

capture = cv2.VideoCapture(str(VIDEO))

if not capture.isOpened():
    raise RuntimeError(f"Could not open video: {VIDEO}")

total_video_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
fps = capture.get(cv2.CAP_PROP_FPS)

print("Video:", VIDEO)
print("Video frames:", total_video_frames)
print("FPS:", fps)
print("Processing every", FRAME_INTERVAL, "frames")
print("Maximum frames to read:", MAX_FRAMES)

track_embeddings = {}
track_confidences = {}
track_species = {}

frame_number = 0
processed_frames = 0

try:
    while frame_number < MAX_FRAMES:
        ok, frame_bgr = capture.read()

        if not ok:
            break

        current_frame = frame_number
        frame_number += 1

        if current_frame % FRAME_INTERVAL != 0:
            continue

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        result = pipeline.process_frame(frame_rgb)
        processed_frames += 1

        for track in result.get("tracks", []):
            species = str(
                track.get("species") or track.get("class_name") or ""
            ).lower()

            if species != "elephant":
                continue

            if not track.get("detection_observed", False):
                continue

            if not track.get("track_confirmed", True):
                continue

            embedding = track.get("appearance_embedding")

            if embedding is None:
                continue

            embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)

            if (
                embedding.size != 1280
                or not np.all(np.isfinite(embedding))
            ):
                continue

            norm = np.linalg.norm(embedding)

            if norm < 1e-8:
                continue

            embedding = embedding / norm

            track_id = str(track.get("track_id"))

            track_embeddings.setdefault(track_id, [])

            if len(track_embeddings[track_id]) < MAX_EMBEDDINGS_PER_TRACK:
                track_embeddings[track_id].append(embedding)

            track_confidences.setdefault(track_id, []).append(
                float(track.get("confidence", 0.0))
            )

            track_species[track_id] = species

        if processed_frames % 50 == 0:
            print(
                f"Processed {processed_frames} frames; "
                f"elephant tracks: {len(track_embeddings)}"
            )

finally:
    capture.release()

pipeline.reset_tracker()

print("\n" + "=" * 65)
print("RE-ID MATCH RESULTS")
print("=" * 65)

if not track_embeddings:
    print("No confirmed elephant tracks with valid embeddings were found.")

for track_id, embeddings in sorted(track_embeddings.items()):
    print(f"\nTrack ID: {track_id}")
    print("Embedding samples:", len(embeddings))

    if len(embeddings) < MIN_EMBEDDINGS:
        print("RESULT: INSUFFICIENT EVIDENCE")
        continue

    average = np.mean(np.stack(embeddings), axis=0)
    norm = np.linalg.norm(average)

    if norm < 1e-8:
        print("RESULT: INVALID AVERAGE EMBEDDING")
        continue

    average = average / norm

    features = {
        "appearance_embedding": average.tolist(),
        "feature_version": 2
    }

    match = service.find_best_match(
        features,
        species="elephant"
    )

    print("Average detection confidence:",
          round(float(np.mean(track_confidences[track_id])), 3))
    print("Best score:", round(float(match.get("score", 0)), 4))
    print("Reason:", match.get("reason"))
    print("Accepted:", match.get("matched"))
    print("Matched identity:", match.get("animal_id"))

    print("Top candidates:")
    for candidate in match.get("candidates", [])[:5]:
        print(
            " ",
            candidate.get("animal_id"),
            "score =", round(float(candidate.get("score", 0)), 4)
        )

print("\n" + "=" * 65)
print("TEST SUMMARY")
print("=" * 65)
print("Frames read:", frame_number)
print("Frames processed:", processed_frames)
print("Elephant tracks:", len(track_embeddings))
print("Test database:", test_db.name)

production_hash_after = sha256(DB)

if production_hash_before == production_hash_after:
    print("PRODUCTION DATABASE CHECK: UNCHANGED")
else:
    print("WARNING: Production database file hash changed.")
    print("Do not continue until the database change is investigated.")

print("\nTest completed. No identity registration or profile update was called.")

