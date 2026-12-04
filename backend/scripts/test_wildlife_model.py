import sys
from pathlib import Path
import cv2
import json

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from app.services.wildlife_model_service import wildlife_model_service


IMAGE_PATH = Path("test_images/test_wildlife.jpg")
CONFIDENCE = 0.25


# --------------------------------------------------
# CHECK IMAGE
# --------------------------------------------------

if not IMAGE_PATH.exists():
    raise FileNotFoundError(
        f"Test image not found: {IMAGE_PATH.resolve()}"
    )

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise ValueError("Unable to read test image")


# --------------------------------------------------
# RUN PREDICTION
# --------------------------------------------------

detections = wildlife_model_service.predict(
    image=image,
    confidence=CONFIDENCE
)


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 60)
print("NIGHTFIELD WILDLIFE MODEL TEST")
print("=" * 60)

print("\nModel Information:")
print(
    json.dumps(
        wildlife_model_service.get_model_info(),
        indent=4
    )
)

print("\nDetected Animals:")
print(
    json.dumps(
        detections,
        indent=4
    )
)

print("\nTotal Detections:", len(detections))

if detections:
    print("\nDetected Classes:")
    for detection in detections:
        print(
            f"{detection['animal']} | "
            f"Confidence: {detection['confidence']} | "
            f"Bounding Box: {detection['bbox']}"
        )
else:
    print("No animals detected in the test image.")

print("\nTEST COMPLETED")