import os
import torch


PROJECT_NAME = "Nightfield Wildlife Monitoring"

API_PREFIX = "/api"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DETECTION_THRESHOLD = float(
    os.getenv("DETECTION_THRESHOLD", "0.25")
)

TRACKER_MAX_AGE = int(
    os.getenv("TRACKER_MAX_AGE", "30")
)

TRACKER_N_INIT = int(
    os.getenv("TRACKER_N_INIT", "3")
)

IMAGE_SIZE = 640