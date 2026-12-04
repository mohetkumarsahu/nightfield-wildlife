# Nightfield Re-ID Backend Integration — v1

## Package contents

- reid_matcher.py
- reid_config_v1.json
- INTEGRATION_GUIDE.md

## Destination

Copy the files into a new folder in the existing backend:

backend/app/services/reid_v1/

Do not overwrite existing services.

## Requirements

The matcher uses NumPy.

Install if needed:

    pip install numpy

## Expected feature format

The matcher expects the feature dictionary to contain:

    {
        "appearance": numpy_vector,
        "color": numpy_vector,
        "shape": numpy_vector,
        "landmarks": numpy_vector
    }

The feature vectors must be generated consistently by the existing
AnimalFeatureExtractor. Do not mix embeddings from different model
versions without validation.

## Example usage

    from app.services.reid_v1.reid_matcher import match_animal

    result = match_animal(
        query_features=reid_features,
        gallery=gallery,
        species="elephant"
    )

    print(result)

Gallery entries must have this structure:

    gallery = [
        {
            "animal_id": "Elephant-1",
            "species": "elephant",
            "features": {
                "appearance": appearance_vector,
                "color": color_vector,
                "shape": shape_vector,
                "landmarks": landmark_vector
            }
        }
    ]

## Integration rules

1. Keep the current YOLO detector and DeepSORT tracker.
2. Keep the existing AnimalFeatureExtractor.
3. Keep the existing AnimalReIDService and SQLite schema.
4. Call the matcher only after feature extraction.
5. Treat candidate_animal_id as a suggestion, not an assignment.
6. Only update animal_id after a separate verification/assignment step.
7. Keep UNKNOWN observations available for later review.
8. Do not compare different species.
9. Validate embedding dimensions and model versions.
10. Do not import Colab track IDs as permanent backend identities.

## Threshold warning

The thresholds in reid_config_v1.json are experimental.
They are not calibrated production thresholds or identity probabilities.

## Important

This package does not connect to SQLite and does not modify database
records. Backend integration must be reviewed and tested before enabling
identity assignment.