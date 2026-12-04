import os
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[2]
PERSISTENT_ROOT = os.getenv("NIGHTFIELD_STORAGE_DIR")

if PERSISTENT_ROOT:
    STORAGE_ROOT = Path(PERSISTENT_ROOT)
    DATA_DIR = STORAGE_ROOT
    UPLOAD_DIR = STORAGE_ROOT / "uploads"
    PROCESSED_DIR = STORAGE_ROOT / "processed"
    VIDEO_OUTPUT_DIR = STORAGE_ROOT / "processed_videos"
else:
    DATA_DIR = BACKEND_ROOT / "data"
    UPLOAD_DIR = BACKEND_ROOT / "uploads"
    PROCESSED_DIR = BACKEND_ROOT / "processed"
    VIDEO_OUTPUT_DIR = BACKEND_ROOT / "processed_videos"

for directory in (DATA_DIR, UPLOAD_DIR, PROCESSED_DIR, VIDEO_OUTPUT_DIR):
    directory.mkdir(parents=True, exist_ok=True)

OUTPUT_DIR = VIDEO_OUTPUT_DIR
PROCESSED_VIDEO_DIR = VIDEO_OUTPUT_DIR
