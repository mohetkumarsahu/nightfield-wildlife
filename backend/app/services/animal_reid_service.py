
import math
from collections import defaultdict

from app.services.animal_registry_service import animal_registry_service


class AnimalReIDService:
    """
    Animal Re-Identification service.

    Permanent identities are stored through AnimalRegistryService.

    Matching signals:
    - Appearance embeddings
    - Reliable morphology measurements
    - Optional thermal measurements
    - Species compatibility
    - Camera compatibility

    The service avoids forced matches when evidence is insufficient.
    """

    MATCH_THRESHOLD = 0.95
    MIN_MATCH_MARGIN = 0.08

    PROFILE_UPDATE_MIN_SIMILARITY = 0.90

    FEATURE_WEIGHTS = {
        "appearance": 0.45,
        "morphology": 0.40,
        "thermal": 0.15,
    }

    MAX_APPEARANCE_SAMPLES = 100
    MAX_APPEARANCE_GALLERY = 12
    APPEARANCE_GALLERY_DUPLICATE_THRESHOLD = 0.995

    def __init__(self):

        self.registry = animal_registry_service

        # session_id -> track_id -> animal_id
        self.session_tracks = defaultdict(dict)

    # =========================================================
    # NORMALIZATION
    # =========================================================

    @staticmethod
    def normalize_species(species):

        if not species:
            return "unknown"

        return str(species).strip().lower()

    @staticmethod
    def normalize_features(features):

        if not isinstance(features, dict):
            return {}

        normalized = {}

        embedding = features.get(
            "appearance_embedding"
        )

        if isinstance(embedding, (list, tuple)):

            try:

                embedding = [
                    float(value)
                    for value in embedding
                ]

                valid_embedding = (
                    bool(embedding)
                    and all(
                        math.isfinite(value)
                        for value in embedding
                    )
                    and any(
                        value != 0.0
                        for value in embedding
                    )
                )

                if valid_embedding:
                    normalized[
                        "appearance_embedding"
                    ] = embedding

            except (TypeError, ValueError):
                pass

        morphology = features.get("morphology")

        if isinstance(morphology, dict):

            clean_morphology = {}

            for key, value in morphology.items():

                try:

                    value = float(value)

                    if math.isfinite(value):
                        clean_morphology[str(key)] = value

                except (TypeError, ValueError):
                    continue

            if clean_morphology:
                normalized["morphology"] = clean_morphology

        thermal = features.get("thermal")

        if isinstance(thermal, dict):

            clean_thermal = {}

            for key, value in thermal.items():

                try:

                    value = float(value)

                    if math.isfinite(value):
                        clean_thermal[str(key)] = value

                except (TypeError, ValueError):
                    continue

            if clean_thermal:
                normalized["thermal"] = clean_thermal

        for key in (
            "camera_id",
            "sensor_id",
            "feature_version"
        ):

            if key in features:
                normalized[key] = features[key]

        return normalized

    # =========================================================
    # CAMERA COMPATIBILITY
    # =========================================================

    @staticmethod
    def camera_compatible(first, second):

        first_camera = first.get("camera_id")
        second_camera = second.get("camera_id")

        if first_camera and second_camera:
            return str(first_camera) == str(second_camera)

        return True

    # =========================================================
    # APPEARANCE SIMILARITY
    # =========================================================

    @staticmethod
    def cosine_similarity(first, second):

        if not first or not second:
            return None

        if len(first) != len(second):
            return None

        try:

            dot_product = sum(
                a * b
                for a, b in zip(first, second)
            )

            norm_first = math.sqrt(
                sum(a * a for a in first)
            )

            norm_second = math.sqrt(
                sum(b * b for b in second)
            )

            if (
                norm_first <= 1e-12
                or norm_second <= 1e-12
            ):
                return None

            cosine = (
                dot_product
                / (norm_first * norm_second)
            )

            if not math.isfinite(cosine):
                return None

            return max(0.0, min(1.0, cosine))

        except (
            TypeError,
            ValueError,
            OverflowError
        ):
            return None

    def appearance_similarity(self, first, second):

        first_embedding = first.get(
            "appearance_embedding"
        )

        second_embedding = second.get(
            "appearance_embedding"
        )

        if (
            first_embedding is None
            or second_embedding is None
        ):
            return None

        return self.cosine_similarity(
            first_embedding,
            second_embedding
        )

    # =========================================================
    # NUMERIC FEATURE SIMILARITY
    # =========================================================

    @staticmethod
    def numeric_feature_similarity(first, second):

        if not first or not second:
            return None

        shared_keys = (
            set(first.keys())
            & set(second.keys())
        )

        differences = []

        for key in shared_keys:

            try:

                a = float(first[key])
                b = float(second[key])

                if (
                    not math.isfinite(a)
                    or not math.isfinite(b)
                ):
                    continue

                denominator = max(
                    abs(a),
                    abs(b),
                    1e-6
                )

                relative_difference = (
                    abs(a - b) / denominator
                )

                similarity = math.exp(
                    -2.0 * relative_difference
                )

                differences.append(similarity)

            except (
                TypeError,
                ValueError,
                ZeroDivisionError,
                OverflowError
            ):
                continue

        if not differences:
            return None

        return sum(differences) / len(differences)

    # =========================================================
    # MORPHOLOGY SIMILARITY
    # =========================================================

    def morphology_similarity(self, first, second):

        return self.numeric_feature_similarity(
            first.get("morphology", {}),
            second.get("morphology", {})
        )

    # =========================================================
    # THERMAL SIMILARITY
    # =========================================================

    def thermal_similarity(self, first, second):

        return self.numeric_feature_similarity(
            first.get("thermal", {}),
            second.get("thermal", {})
        )

    # =========================================================
    # SPECIES COMPATIBILITY
    # =========================================================

    def species_compatible(
        self,
        first_species,
        second_species
    ):

        first_species = self.normalize_species(
            first_species
        )

        second_species = self.normalize_species(
            second_species
        )

        if (
            first_species == "unknown"
            or second_species == "unknown"
        ):
            return first_species == second_species

        return first_species == second_species

    # =========================================================
    # COMBINED MATCH SCORE
    # =========================================================

    def calculate_match_score(
        self,
        candidate_features,
        stored_features,
        candidate_species,
        stored_species
    ):

        if not self.species_compatible(
            candidate_species,
            stored_species
        ):

            return 0.0, {
                "species_compatible": False,
                "matchable": False
            }

        if not self.camera_compatible(
            candidate_features,
            stored_features
        ):

            return 0.0, {
                "species_compatible": True,
                "camera_compatible": False,
                "matchable": False
            }

        appearance_score = (
            self.appearance_similarity(
                candidate_features,
                stored_features
            )
        )

        morphology_score = (
            self.morphology_similarity(
                candidate_features,
                stored_features
            )
        )

        thermal_score = (
            self.thermal_similarity(
                candidate_features,
                stored_features
            )
        )

        available_scores = {
            "appearance": appearance_score,
            "morphology": morphology_score,
            "thermal": thermal_score
        }

        weighted_total = 0.0
        available_weight = 0.0

        for feature_name, score in available_scores.items():

            if score is None:
                continue

            weight = self.FEATURE_WEIGHTS[
                feature_name
            ]

            weighted_total += score * weight
            available_weight += weight

        details = {
            "appearance_similarity": appearance_score,
            "morphology_similarity": morphology_score,
            "thermal_similarity": thermal_score,
            "species_compatible": True,
            "camera_compatible": True
        }

        if available_weight <= 0:

            details["matchable"] = False

            return 0.0, details

        final_score = (
            weighted_total / available_weight
        )

        details["matchable"] = True

        return round(final_score, 4), details

    # =========================================================
    # PROFILE READING
    # =========================================================

    @staticmethod
    def profile_to_features(profile):

        if not isinstance(profile, dict):
            return {}

        if (
            "features" in profile
            and isinstance(profile["features"], dict)
        ):

            return AnimalReIDService.normalize_features(
                profile["features"]
            )

        return AnimalReIDService.normalize_features(
            profile
        )

    # =========================================================
    # FIND BEST MATCH
    # =========================================================

    def find_best_match(
        self,
        features,
        species="unknown",
        excluded_animal_ids=None
    ):
        """
        Match using appearance-embedding cosine similarity.

        Rules:
        - Similarity >= 0.95: accept the highest-scoring existing ID.
        - Similarity < 0.95: return unmatched so register_track
          can create a new permanent identity.
        - Excluded IDs are never considered.
        - Species and camera compatibility are retained.
        """

        features = self.normalize_features(features)
        species = self.normalize_species(species)

        candidate_embedding = features.get(
            "appearance_embedding"
        )

        excluded_animal_ids = {
            str(animal_id)
            for animal_id in (excluded_animal_ids or set())
        }

        if not candidate_embedding:
            return {
                "matched": False,
                "animal_id": None,
                "score": 0.0,
                "reason": "No comparable animal profiles available",
                "candidates": []
            }

        animals = self.registry.get_animals(
            limit=10000,
            offset=0
        )

        candidates = []

        for animal in animals:

            animal_id = str(animal.get("animal_id"))

            if animal_id in excluded_animal_ids:
                continue

            stored_species = self.normalize_species(
                animal.get("species")
            )

            if not self.species_compatible(
                species,
                stored_species
            ):
                continue

            profile = animal.get("profile", {})

            if not isinstance(profile, dict):
                continue

            stored_features = self.profile_to_features(
                profile
            )

            if not self.camera_compatible(
                features,
                stored_features
            ):
                continue

            templates = []

            # Existing average embedding.
            old_average = stored_features.get(
                "appearance_embedding"
            )

            if old_average:
                templates.append(old_average)

            # Existing appearance gallery.
            gallery = profile.get(
                "appearance_gallery", []
            )

            if isinstance(gallery, list):
                for raw_embedding in gallery:

                    clean_features = self.normalize_features({
                        "appearance_embedding": raw_embedding
                    })

                    embedding = clean_features.get(
                        "appearance_embedding"
                    )

                    if (
                        embedding
                        and len(embedding) == len(candidate_embedding)
                    ):
                        templates.append(embedding)

            # Remove duplicate templates.
            unique_templates = []

            for template in templates:

                if len(template) != len(candidate_embedding):
                    continue

                duplicate = any(
                    (
                        self.cosine_similarity(template, existing)
                        or 0.0
                    ) >= self.APPEARANCE_GALLERY_DUPLICATE_THRESHOLD
                    for existing in unique_templates
                )

                if not duplicate:
                    unique_templates.append(template)

            if not unique_templates:
                continue

            # Compare against every stored appearance template.
            scores = []

            for template in unique_templates:

                score = self.cosine_similarity(
                    candidate_embedding,
                    template
                )

                if score is not None:
                    scores.append(score)

            if not scores:
                continue

            best_score = max(scores)

            candidates.append({
                "animal_id": animal_id,
                "species": stored_species,
                "score": round(best_score, 4),
                "details": {
                    "appearance_similarity": round(best_score, 4),
                    "gallery_templates_compared": len(unique_templates),
                    "species_compatible": True,
                    "camera_compatible": True,
                    "matchable": True
                }
            })

        candidates.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        if not candidates:
            return {
                "matched": False,
                "animal_id": None,
                "score": 0.0,
                "reason": "No comparable animal profiles available",
                "candidates": []
            }

        best = candidates[0]

        # Accept the best candidate only at 95% or higher.
        if best["score"] >= self.MATCH_THRESHOLD:
            return {
                "matched": True,
                "animal_id": best["animal_id"],
                "score": best["score"],
                "reason": "Appearance similarity is at least 95%",
                "details": best["details"],
                "candidates": candidates[:5]
            }

        # Below 95%: register_track will create a new ID
        # when allow_new_identity=True.
        return {
            "matched": False,
            "animal_id": None,
            "score": best["score"],
            "reason": "Best match below threshold",
            "best_candidate": best,
            "candidates": candidates[:5]
        }

    # =========================================================
    # CREATE NEW ANIMAL
    # =========================================================

    def create_new_animal(
        self,
        species="unknown",
        features=None
    ):

        features = self.normalize_features(
            features or {}
        )

        profile = {
            "features": features,
            "feature_version": 2,
            "profile_samples": 1,
            "appearance_samples": (
                1
                if features.get("appearance_embedding")
                else 0
            ),
            "appearance_gallery": (
                [features["appearance_embedding"]]
                if features.get("appearance_embedding")
                else []
            ),
            "morphology_samples": (
                1
                if features.get("morphology")
                else 0
            )
        }

        return self.registry.create_animal(
            species=species or "unknown",
            profile=profile
        )

    # =========================================================
    # UPDATE EXISTING ANIMAL PROFILE
    # =========================================================

    def update_track_profile(
        self,
        animal_id,
        features,
        confidence=1.0,
        min_confidence=0.70,
        appearance_embeddings=None
    ):
        """
        Update an animal's appearance profile through a
        normalized running average.

        Rejects an embedding if it is too dissimilar to
        the existing appearance profile.

        When appearance_embeddings is supplied, process each
        embedding independently through the same similarity and
        gallery safeguards.
        """

        # Batch mode: update the profile using multiple independent
        # observations while retaining all existing safeguards.
        if appearance_embeddings is not None:

            if not isinstance(appearance_embeddings, (list, tuple)):
                return False

            updated_any = False

            for embedding in appearance_embeddings:

                if not isinstance(embedding, (list, tuple)):
                    continue

                batch_features = dict(features or {})
                batch_features["appearance_embedding"] = embedding

                updated = self.update_track_profile(
                    animal_id=animal_id,
                    features=batch_features,
                    confidence=confidence,
                    min_confidence=min_confidence,
                    appearance_embeddings=None
                )

                if updated:
                    updated_any = True

            return updated_any

        if not isinstance(features, dict):
            return False

        try:

            confidence = float(confidence)
            min_confidence = float(min_confidence)

            if (
                not math.isfinite(confidence)
                or confidence < min_confidence
                or confidence > 1.0
            ):
                return False

            normalized_features = (
                self.normalize_features(features)
            )

            new_embedding = (
                normalized_features.get(
                    "appearance_embedding"
                )
            )

            if not new_embedding:
                return False

            new_norm = math.sqrt(
                sum(
                    value * value
                    for value in new_embedding
                )
            )

            if new_norm <= 1e-12:
                return False

            new_embedding = [
                value / new_norm
                for value in new_embedding
            ]

            animal = self.registry.get_animal(
                animal_id
            )

            if animal is None:
                return False

            profile = animal.get(
                "profile", {}
            )

            if not isinstance(profile, dict):
                return False

            stored_features = profile.get(
                "features", {}
            )

            if not isinstance(stored_features, dict):
                stored_features = {}

            old_embedding = stored_features.get(
                "appearance_embedding"
            )

            # First appearance sample.
            if old_embedding is None:

                averaged_embedding = new_embedding
                sample_count = 1

            else:

                old_embedding = [
                    float(value)
                    for value in old_embedding
                ]

                if len(old_embedding) != len(new_embedding):
                    return False

                if not all(
                    math.isfinite(value)
                    for value in old_embedding
                ):
                    return False

                old_norm = math.sqrt(
                    sum(
                        value * value
                        for value in old_embedding
                    )
                )

                if old_norm <= 1e-12:
                    return False

                old_embedding = [
                    value / old_norm
                    for value in old_embedding
                ]

                similarity = self.cosine_similarity(
                    old_embedding,
                    new_embedding
                )

                if (
                    similarity is None
                    or similarity
                    < self.PROFILE_UPDATE_MIN_SIMILARITY
                ):
                    return False

                sample_count = int(
                    profile.get(
                        "appearance_samples", 1
                    )
                )

                sample_count = max(
                    1,
                    sample_count
                )

                effective_count = min(
                    sample_count,
                    self.MAX_APPEARANCE_SAMPLES
                )

                averaged_embedding = [
                    (
                        old_embedding[index]
                        * effective_count
                        + new_embedding[index]
                    )
                    / (effective_count + 1)
                    for index in range(
                        len(new_embedding)
                    )
                ]

                average_norm = math.sqrt(
                    sum(
                        value * value
                        for value in averaged_embedding
                    )
                )

                if average_norm <= 1e-12:
                    return False

                averaged_embedding = [
                    value / average_norm
                    for value in averaged_embedding
                ]

                sample_count = min(
                    sample_count + 1,
                    self.MAX_APPEARANCE_SAMPLES
                )

            # Maintain a bounded gallery of diverse, reliable
            # appearance representatives.
            gallery = profile.get(
                "appearance_gallery", []
            )

            if not isinstance(gallery, list):
                gallery = []

            clean_gallery = []

            for raw_embedding in gallery:
                clean = self.normalize_features({
                    "appearance_embedding": raw_embedding
                }).get("appearance_embedding")

                if (
                    clean
                    and len(clean) == len(new_embedding)
                ):
                    clean_gallery.append(clean)

            # Migrate the previous average into the gallery when
            # upgrading an existing profile.
            if old_embedding is not None:
                if not any(
                    self.cosine_similarity(old_embedding, item)
                    >= self.APPEARANCE_GALLERY_DUPLICATE_THRESHOLD
                    for item in clean_gallery
                ):
                    clean_gallery.append(old_embedding)

            # Keep diverse samples rather than repeated near-identical
            # frames from the same appearance.
            is_duplicate = any(
                self.cosine_similarity(new_embedding, item)
                >= self.APPEARANCE_GALLERY_DUPLICATE_THRESHOLD
                for item in clean_gallery
            )

            if not is_duplicate:
                clean_gallery.append(new_embedding)

            profile["appearance_gallery"] = (
                clean_gallery[-self.MAX_APPEARANCE_GALLERY:]
            )

            # Save the existing normalized running average too.
            stored_features[
                "appearance_embedding"
            ] = averaged_embedding

            for key in (
                "camera_id",
                "sensor_id",
                "feature_version"
            ):

                if key in normalized_features:
                    stored_features[key] = (
                        normalized_features[key]
                    )

            profile["features"] = stored_features

            profile["appearance_samples"] = sample_count

            profile["profile_samples"] = (
                int(
                    profile.get("profile_samples", 1)
                ) + 1
            )

            return self.registry.update_animal_profile(
                animal_id,
                profile
            )

        except (
            TypeError,
            ValueError,
            OverflowError
        ):
            return False

    # =========================================================
    # SPLIT CONFLICTING TRACK IDENTITY
    # =========================================================

    def split_track_identity(
        self,
        session_id,
        track_id,
        species="unknown",
        features=None,
        confidence=None,
        bbox=None,
        frame_number=None,
        timestamp_seconds=None,
        video_history_id=None
    ):
        """
        Assign a fresh permanent identity to a conflicting track.

        Only observations belonging to this session and track
        are reassigned. Other animal observations are preserved.
        """

        session_id = str(session_id)
        track_id = str(track_id)

        features = self.normalize_features(
            features or {}
        )

        species = self.normalize_species(species)

        session_mapping = self.session_tracks[
            session_id
        ]

        previous_animal_id = session_mapping.get(
            track_id
        )

        new_animal_id = self.create_new_animal(
            species=species,
            features=features
        )

        try:

            reassignment = (
                self.registry.reassign_track_observations(
                    session_id=session_id,
                    track_id=track_id,
                    new_animal_id=new_animal_id
                )
            )

        except Exception:

            # Avoid leaving a newly-created profile without
            # a corresponding mapping if reassignment fails.
            raise

        session_mapping[track_id] = new_animal_id

        return {
            "animal_id": new_animal_id,
            "previous_animal_id": previous_animal_id,
            "identity_status": "split_new_identity",
            "matched_existing": False,
            "match_score": 0.0,
            "reassignment": reassignment
        }

    # =========================================================
    # REGISTER / REUSE ID FOR TRACK
    # =========================================================

    
    def register_track(
        self,
        session_id,
        track_id,
        species="unknown",
        confidence=None,
        bbox=None,
        features=None,
        frame_number=None,
        timestamp_seconds=None,
        video_history_id=None,
        forbidden_animal_ids=None,
        allow_new_identity=False
    ):
        """
        Assign or reuse a permanent Animal ID for a track.

        Rules:
        1. Reuse an existing session mapping.
        2. Accept a sufficiently strong, unambiguous existing match.
        3. Keep ambiguous matches pending.
        4. Create a new provisional identity only when explicitly allowed
        and the result is safely unmatched.
        """

        session_id = str(session_id)
        track_id = str(track_id)

        session_mapping = self.session_tracks[session_id]

        # -----------------------------------------------------
        # REUSE EXISTING SESSION MAPPING
        # -----------------------------------------------------

        if track_id in session_mapping:

            animal_id = session_mapping[track_id]

            return {
                "animal_id": animal_id,
                "identity_status": "session_reused",
                "matched_existing": True,
                "match_score": None,
                "match_details": None
            }

        # -----------------------------------------------------
        # NORMALIZE INPUT
        # -----------------------------------------------------

        features = self.normalize_features(features or {})
        species = self.normalize_species(species)

        forbidden_animal_ids = {
            str(animal_id)
            for animal_id in (forbidden_animal_ids or set())
            if animal_id is not None
        }

        # -----------------------------------------------------
        # FIND EXISTING ANIMAL
        # -----------------------------------------------------

        match_result = self.find_best_match(
            features=features,
            species=species,
            excluded_animal_ids=forbidden_animal_ids
        )

        # -----------------------------------------------------
        # ACCEPT EXISTING MATCH
        # -----------------------------------------------------

        if match_result.get("matched"):

            animal_id = match_result.get("animal_id")

            if animal_id is None:
                raise RuntimeError(
                    "Matched identity did not return an animal_id."
                )

            identity_status = "matched_provisional"
            matched_existing = True
            match_score = match_result.get("score")

        else:

            reason = match_result.get("reason", "Unknown")

            # Ambiguous matches must NEVER create a new identity
            # automatically. Keep them pending for review/evidence.
            if "Ambiguous" in reason:

                return {
                    "animal_id": None,
                    "identity_status": "ambiguous_pending",
                    "matched_existing": False,
                    "match_score": match_result.get("score"),
                    "match_details": match_result
                }

            # New identity creation is allowed only at the
            # explicit end-of-video registration stage.
            safe_to_create = reason in (
                "No comparable animal profiles available",
                "Best match below threshold"
            )

            if not allow_new_identity or not safe_to_create:

                return {
                    "animal_id": None,
                    "identity_status": "unmatched_pending",
                    "matched_existing": False,
                    "match_score": match_result.get("score"),
                    "match_details": match_result
                }

            # -------------------------------------------------
            # CREATE NEW PROVISIONAL ANIMAL
            # -------------------------------------------------

            animal_id = self.create_new_animal(
                species=species,
                features=features
            )

            if animal_id is None:
                raise RuntimeError(
                    "Animal registry failed to create a new identity."
                )

            identity_status = "new_provisional"
            matched_existing = False
            match_score = match_result.get("score", 0.0)

        # -----------------------------------------------------
        # REGISTER SESSION MAPPING
        # -----------------------------------------------------

        session_mapping[track_id] = animal_id

        # -----------------------------------------------------
        # SAVE OBSERVATION
        # -----------------------------------------------------

        self.registry.record_observation(
            animal_id=animal_id,
            session_id=session_id,
            track_id=track_id,
            species=species,
            confidence=confidence,
            bbox=bbox,
            features=features,
            frame_number=frame_number,
            timestamp_seconds=timestamp_seconds,
            video_history_id=video_history_id
        )

        return {
            "animal_id": animal_id,
            "identity_status": identity_status,
            "matched_existing": matched_existing,
            "match_score": match_score,
            "match_details": match_result
        }

    # =========================================================
    # SESSION MANAGEMENT
    # =========================================================

    def end_session(self, session_id):
        """
        Clear temporary track mappings.

        Permanent animal profiles and observations
        remain stored in SQLite.
        """

        session_id = str(session_id)

        self.session_tracks.pop(
            session_id,
            None
        )

    def get_session_mapping(self, session_id):

        return dict(
            self.session_tracks.get(
                str(session_id),
                {}
            )
        )
# =========================================================
# GLOBAL SERVICE INSTANCE
# =========================================================
animal_reid_service = AnimalReIDService()