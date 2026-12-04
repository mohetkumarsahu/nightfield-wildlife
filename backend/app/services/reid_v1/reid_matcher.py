
"""
Nightfield Elephant Re-ID Matcher
Version: 1.0

This module provides candidate scoring only.
It does not create or permanently assign animal IDs.
"""

import numpy as np


DEFAULT_WEIGHTS = {
    "appearance": 0.55,
    "color": 0.20,
    "shape": 0.15,
    "landmarks": 0.10
}

DEFAULT_THRESHOLDS = {
    "match_candidate": 0.80,
    "review_required": 0.65,
    "minimum_margin": 0.03,
    "minimum_features": 3
}


def cosine_similarity(a, b):
    if a is None or b is None:
        return None

    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)

    if a.shape != b.shape:
        return None

    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return None

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a < 1e-12 or norm_b < 1e-12:
        return None

    return float(
        np.clip(np.dot(a, b) / (norm_a * norm_b), -1.0, 1.0)
    )


def compare_features(query_features, gallery_features, weights=None):
    weights = weights or DEFAULT_WEIGHTS

    scores = {}
    active_weights = {}

    for name, weight in weights.items():
        score = cosine_similarity(
            query_features.get(name),
            gallery_features.get(name)
        )

        scores[name] = score

        if score is not None:
            active_weights[name] = weight

    if not active_weights:
        return None, scores, 0

    total_weight = sum(active_weights.values())

    combined = sum(
        scores[name] * weight
        for name, weight in active_weights.items()
    ) / total_weight

    return float(combined), scores, len(active_weights)


def match_animal(
    query_features,
    gallery,
    species="elephant",
    weights=None,
    thresholds=None
):
    """
    Parameters
    ----------
    query_features:
        {
            "appearance": vector,
            "color": vector,
            "shape": vector,
            "landmarks": vector
        }

    gallery:
        List of dictionaries:
        {
            "animal_id": "Elephant-1",
            "species": "elephant",
            "features": {...}
        }

    Returns
    -------
    Candidate result. No permanent identity assignment.
    """

    weights = weights or DEFAULT_WEIGHTS

    limits = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        limits.update(thresholds)

    candidates = []

    for animal in gallery:

        if str(animal.get("species", "")).lower() != species.lower():
            continue

        feature_data = animal.get("features", {})

        score, modality_scores, feature_count = compare_features(
            query_features,
            feature_data,
            weights
        )

        if score is None:
            continue

        candidates.append({
            "animal_id": animal.get("animal_id"),
            "species": species,
            "similarity": score,
            "feature_scores": modality_scores,
            "available_features": feature_count
        })

    candidates.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    if not candidates:
        return {
            "animal_id": None,
            "candidate_animal_id": None,
            "identity_status": "unknown",
            "matched_existing": False,
            "match_score": None,
            "match_details": {},
            "reason": "No valid gallery candidates"
        }

    best = candidates[0]

    second_score = (
        candidates[1]["similarity"]
        if len(candidates) > 1 else None
    )

    margin = (
        best["similarity"] - second_score
        if second_score is not None else None
    )

    if best["available_features"] < limits["minimum_features"]:
        status = "unknown"
        reason = "Insufficient valid feature modalities"

    elif best["similarity"] < limits["review_required"]:
        status = "unknown"
        reason = "Similarity below review threshold"

    elif margin is not None and margin < limits["minimum_margin"]:
        status = "review_required"
        reason = "Top candidates have ambiguous similarity"

    elif best["similarity"] >= limits["match_candidate"]:
        status = "match_candidate"
        reason = "Strong experimental similarity; verification required"

    else:
        status = "review_required"
        reason = "Intermediate similarity; manual review required"

    return {
        # Deliberately never assign a permanent animal_id here.
        "animal_id": None,
        "candidate_animal_id": best["animal_id"],
        "identity_status": status,
        "matched_existing": False,
        "match_score": best["similarity"],
        "second_best_score": second_score,
        "match_margin": margin,
        "match_details": best["feature_scores"],
        "available_features": best["available_features"],
        "reason": reason,
        "top_candidates": candidates[:5]
    }
