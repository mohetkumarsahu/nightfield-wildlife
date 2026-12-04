
import cv2
import numpy as np

from typing import Optional, Dict, Any, Tuple


class AnimalFeatureExtractor:
    """
    Extract geometric, morphological, ratio and thermal features
    from animal detections.

    Supports:
    1. Segmentation-mask mode
    2. Approximate bounding-box mode

    Units:
        Geometry: pixels
        Area: pixels squared
        Thermal: Celsius, only when radiometric temperature data
                is supplied
    """

    REGION_NAMES = ("head", "ears", "body", "tail")

    def __init__(self):
        self.feature_version = "1.0"

    # =========================================================
    # MAIN ENTRY POINT
    # =========================================================

    def extract(
        self,
        image: np.ndarray,
        bbox: Tuple[float, float, float, float],
        segmentation_masks: Optional[Dict[str, np.ndarray]] = None,
        thermal_frame: Optional[np.ndarray] = None,
        animal_mask: Optional[np.ndarray] = None,
        animal_orientation: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Parameters
        ----------
        image:
            RGB/BGR image.

        bbox:
            (x1, y1, x2, y2) bounding box in image coordinates.

        segmentation_masks:
            Optional dict of region masks:
            {
                "head": mask,
                "ears": mask,
                "body": mask,
                "tail": mask
            }

            Masks can be full-image or crop-sized.

        thermal_frame:
            Optional aligned radiometric temperature array in Celsius.
            This must contain actual temperature values, not RGB values.

        animal_mask:
            Optional full animal silhouette mask.

        animal_orientation:
            Optional orientation hint:
            "left", "right", "unknown".

        Returns
        -------
        Feature dictionary with measurements, ratios,
        thermal statistics and extraction metadata.
        """

        if image is None or not isinstance(image, np.ndarray):
            raise ValueError("A valid image array is required.")

        if image.ndim not in (2, 3):
            raise ValueError("Image must be 2D or 3D.")

        image_height, image_width = image.shape[:2]

        x1, y1, x2, y2 = self._sanitize_bbox(
            bbox,
            image_width,
            image_height
        )

        animal_crop = image[y1:y2, x1:x2]

        if animal_crop.size == 0:
            raise ValueError("Animal bounding box produced an empty crop.")

        crop_height, crop_width = animal_crop.shape[:2]

        # Normalize masks into crop coordinates.
        masks = self._prepare_region_masks(
            segmentation_masks=segmentation_masks,
            animal_mask=animal_mask,
            bbox=(x1, y1, x2, y2),
            image_shape=(image_height, image_width)
        )

        # Preserve the complete animal silhouette separately.
        # A silhouette is not an anatomical head/ear/body/tail mask.
        silhouette_mask = None

        if animal_mask is not None:
            silhouette_mask = self._convert_mask_to_crop(
                animal_mask,
                bbox=(x1, y1, x2, y2),
                image_shape=(image_height, image_width)
            )

        has_silhouette = (
            silhouette_mask is not None
            and np.any(silhouette_mask)
        )

        silhouette = {}

        if has_silhouette:
            silhouette = self._measure_region(silhouette_mask)

            silhouette["area_ratio"] = round(
                silhouette["area"] / float(crop_width * crop_height),
                4
            )

        has_segmentation = bool(masks)

        if not has_segmentation:
            masks = self._build_approximate_masks(
                crop_height=crop_height,
                crop_width=crop_width,
                orientation=animal_orientation
            )

        # -----------------------------------------------------
        # GEOMETRY
        # -----------------------------------------------------

        morphology = {}

        for region_name in self.REGION_NAMES:
            region_mask = masks.get(region_name)

            morphology[region_name] = self._measure_region(
                region_mask
            )

        ratios = self._calculate_ratios(
            morphology=morphology,
            crop_width=crop_width,
            crop_height=crop_height
        )

        # -----------------------------------------------------
        # THERMAL FEATURES
        # -----------------------------------------------------

        thermal = self._extract_thermal_features(
            thermal_frame=thermal_frame,
            bbox=(x1, y1, x2, y2),
            masks=masks,
            image_shape=(image_height, image_width)
        )

        # -----------------------------------------------------
        # FEATURE RESULT
        # -----------------------------------------------------

        return {
            "feature_version": self.feature_version,
            "measurement_source": (
                "segmentation_masks"
                if has_segmentation
                else "silhouette_mask"
                if has_silhouette
                else "bbox_approximation"
            ),
            "measurement_quality": (
                "mask_based"
                if has_segmentation
                else "silhouette_only"
                if has_silhouette
                else "approximate"
            ),
            "units": {
                "length": "pixels",
                "area": "pixels_squared",
                "temperature": "celsius"
            },
            "bounding_box": {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "width": crop_width,
                "height": crop_height,
                "area": crop_width * crop_height
            },
            "morphology": morphology,
            "silhouette": silhouette,
            "ratios": ratios,
            "thermal": thermal
        }

    # =========================================================
    # BOUNDING BOX
    # =========================================================

    @staticmethod
    def _sanitize_bbox(
        bbox,
        image_width,
        image_height
    ):
        if bbox is None or len(bbox) != 4:
            raise ValueError(
                "bbox must contain x1, y1, x2, y2"
            )

        x1, y1, x2, y2 = map(float, bbox)

        if not np.all(np.isfinite([x1, y1, x2, y2])):
            raise ValueError("Bounding box contains invalid values.")

        x1 = int(np.clip(round(x1), 0, image_width))
        y1 = int(np.clip(round(y1), 0, image_height))
        x2 = int(np.clip(round(x2), 0, image_width))
        y2 = int(np.clip(round(y2), 0, image_height))

        if x2 <= x1 or y2 <= y1:
            raise ValueError("Invalid bounding box dimensions.")

        return x1, y1, x2, y2

    # =========================================================
    # MASK PREPARATION
    # =========================================================

    def _prepare_region_masks(
        self,
        segmentation_masks,
        animal_mask,
        bbox,
        image_shape
    ):
        """
        Convert supplied region masks into binary masks
        matching the animal crop.

        Accepts:
        - Full-image masks
        - Crop-sized masks
        """

        x1, y1, x2, y2 = bbox
        image_height, image_width = image_shape

        crop_height = y2 - y1
        crop_width = x2 - x1

        segmentation_masks = segmentation_masks or {}

        prepared = {}

        # Individual region masks
        for region_name in self.REGION_NAMES:
            mask = segmentation_masks.get(region_name)

            if mask is None:
                continue

            mask = self._convert_mask_to_crop(
                mask,
                bbox,
                image_shape
            )

            if mask is not None and np.any(mask):
                prepared[region_name] = mask

        # If an animal silhouette is provided, use it to
        # constrain any supplied region masks.
        if animal_mask is not None:
            silhouette = self._convert_mask_to_crop(
                animal_mask,
                bbox,
                image_shape
            )

            if silhouette is not None:
                for region_name in list(prepared.keys()):
                    prepared[region_name] = cv2.bitwise_and(
                        prepared[region_name],
                        silhouette
                    )

        # Only use mask-based mode when at least one valid
        # region mask is supplied.
        if prepared:
            return prepared

        return {}

    @staticmethod
    def _convert_mask_to_crop(
        mask,
        bbox,
        image_shape
    ):
        if mask is None:
            return None

        mask = np.asarray(mask)

        if mask.ndim == 3:
            mask = mask[:, :, 0]

        if mask.ndim != 2:
            return None

        x1, y1, x2, y2 = bbox
        image_height, image_width = image_shape

        crop_height = y2 - y1
        crop_width = x2 - x1

        # Full-image mask
        if mask.shape == (image_height, image_width):
            mask = mask[y1:y2, x1:x2]

        # Crop-sized mask
        elif mask.shape != (crop_height, crop_width):
            return None

        mask = (mask > 0).astype(np.uint8)

        return mask

    # =========================================================
    # APPROXIMATE REGION MASKS
    # =========================================================

    @staticmethod
    def _build_approximate_masks(
        crop_height,
        crop_width,
        orientation="unknown"
    ):
        """
        Creates rough geometric regions based on the assumption
        that the animal is horizontally aligned.

        These are not anatomical segmentation masks.

        orientation:
            left  -> animal head assumed on left
            right -> animal head assumed on right
            unknown -> default assumed head on left

        For unknown orientations this is only a demo fallback.
        """

        masks = {}

        head_fraction = 0.25
        body_start = 0.20
        body_end = 0.80
        tail_start = 0.78

        # Ears: small upper region near head.
        ear_width_fraction = 0.18
        ear_height_fraction = 0.28

        if orientation not in ("left", "right"):
            orientation = "unknown"

        if orientation in ("right", "unknown"):
            head_x1 = 0
            head_x2 = int(crop_width * head_fraction)

            body_x1 = int(crop_width * body_start)
            body_x2 = int(crop_width * body_end)

            tail_x1 = int(crop_width * tail_start)
            tail_x2 = crop_width

            ears_x1 = 0
            ears_x2 = int(crop_width * ear_width_fraction)

        else:
            head_x1 = int(crop_width * (1 - head_fraction))
            head_x2 = crop_width

            body_x1 = int(crop_width * (1 - body_end))
            body_x2 = int(crop_width * (1 - body_start))

            tail_x1 = 0
            tail_x2 = int(crop_width * (1 - tail_start))

            ears_x1 = int(crop_width * (1 - ear_width_fraction))
            ears_x2 = crop_width

        # Head
        head_mask = np.zeros(
            (crop_height, crop_width),
            dtype=np.uint8
        )

        head_y1 = int(crop_height * 0.15)
        head_y2 = int(crop_height * 0.85)

        head_mask[
            head_y1:head_y2,
            head_x1:head_x2
        ] = 1

        # Ears
        ears_mask = np.zeros_like(head_mask)

        ears_y2 = int(crop_height * ear_height_fraction)

        ears_mask[
            0:ears_y2,
            ears_x1:ears_x2
        ] = 1

        # Body
        body_mask = np.zeros_like(head_mask)

        body_y1 = int(crop_height * 0.20)
        body_y2 = int(crop_height * 0.90)

        body_mask[
            body_y1:body_y2,
            body_x1:body_x2
        ] = 1

        # Tail
        tail_mask = np.zeros_like(head_mask)

        tail_y1 = int(crop_height * 0.35)
        tail_y2 = int(crop_height * 0.75)

        tail_mask[
            tail_y1:tail_y2,
            tail_x1:tail_x2
        ] = 1

        masks["head"] = head_mask
        masks["ears"] = ears_mask
        masks["body"] = body_mask
        masks["tail"] = tail_mask

        return masks

    # =========================================================
    # REGION MEASUREMENTS
    # =========================================================

    @staticmethod
    def _measure_region(mask):
        """
        Calculates region bounding dimensions and area.
        """

        if mask is None or not np.any(mask):
            return {
                "width": 0,
                "height": 0,
                "length": 0,
                "area": 0,
                "aspect_ratio": 0
            }

        ys, xs = np.where(mask > 0)

        x_min = int(xs.min())
        x_max = int(xs.max()) + 1

        y_min = int(ys.min())
        y_max = int(ys.max()) + 1

        width = x_max - x_min
        height = y_max - y_min
        area = int(np.count_nonzero(mask))

        length = max(width, height)

        aspect_ratio = (
            round(width / height, 4)
            if height > 0
            else 0
        )

        return {
            "width": int(width),
            "height": int(height),
            "length": int(length),
            "area": area,
            "aspect_ratio": aspect_ratio
        }

    # =========================================================
    # RATIOS
    # =========================================================

    @staticmethod
    def _safe_ratio(numerator, denominator):
        if denominator is None or denominator <= 0:
            return None

        return round(float(numerator) / float(denominator), 4)

    def _calculate_ratios(
        self,
        morphology,
        crop_width,
        crop_height
    ):
        head = morphology["head"]
        ears = morphology["ears"]
        body = morphology["body"]
        tail = morphology["tail"]

        return {
            "ear_to_head_width_ratio": self._safe_ratio(
                ears["width"],
                head["width"]
            ),
            "ear_to_head_height_ratio": self._safe_ratio(
                ears["height"],
                head["height"]
            ),
            "head_to_body_length_ratio": self._safe_ratio(
                head["length"],
                body["length"]
            ),
            "head_to_body_area_ratio": self._safe_ratio(
                head["area"],
                body["area"]
            ),
            "tail_to_body_length_ratio": self._safe_ratio(
                tail["length"],
                body["length"]
            ),
            "tail_to_body_area_ratio": self._safe_ratio(
                tail["area"],
                body["area"]
            ),
            "body_aspect_ratio": body["aspect_ratio"],
            "animal_bbox_aspect_ratio": self._safe_ratio(
                crop_width,
                crop_height
            )
        }

    # =========================================================
    # THERMAL EXTRACTION
    # =========================================================

    def _extract_thermal_features(
        self,
        thermal_frame,
        bbox,
        masks,
        image_shape
    ):
        """
        Calculates thermal statistics for regions.

        thermal_frame must be a radiometric array with temperature
        values in Celsius. Do not pass a colorized thermal image.
        """

        if thermal_frame is None:
            return {
                "available": False,
                "unit": "celsius",
                "reason": "No radiometric thermal frame provided",
                "regions": {}
            }

        thermal_frame = np.asarray(thermal_frame)

        if thermal_frame.ndim == 3:
            return {
                "available": False,
                "unit": "celsius",
                "reason": "Expected 2D temperature array, not color image",
                "regions": {}
            }

        if thermal_frame.ndim != 2:
            return {
                "available": False,
                "unit": "celsius",
                "reason": "Invalid thermal array dimensions",
                "regions": {}
            }

        x1, y1, x2, y2 = bbox

        image_height, image_width = image_shape

        # Thermal image must align with RGB image spatially.
        if thermal_frame.shape != (image_height, image_width):
            return {
                "available": False,
                "unit": "celsius",
                "reason": "Thermal frame is not spatially aligned with image",
                "regions": {}
            }

        thermal_crop = thermal_frame[y1:y2, x1:x2]

        results = {}

        for region_name in self.REGION_NAMES:
            region_mask = masks.get(region_name)

            if region_mask is None:
                results[region_name] = {
                    "available": False
                }
                continue

            region_values = thermal_crop[region_mask > 0]
            region_values = region_values.astype(np.float32)

            region_values = region_values[
                np.isfinite(region_values)
            ]

            if region_values.size == 0:
                results[region_name] = {
                    "available": False
                }
                continue

            results[region_name] = {
                "available": True,
                "mean_celsius": round(
                    float(np.mean(region_values)), 2
                ),
                "min_celsius": round(
                    float(np.min(region_values)), 2
                ),
                "max_celsius": round(
                    float(np.max(region_values)), 2
                ),
                "std_celsius": round(
                    float(np.std(region_values)), 2
                ),
                "pixel_count": int(region_values.size)
            }

        whole_animal_values = thermal_crop[
            np.isfinite(thermal_crop)
        ]

        whole_animal = {
            "available": False
        }

        if whole_animal_values.size > 0:
            whole_animal = {
                "available": True,
                "mean_celsius": round(
                    float(np.mean(whole_animal_values)), 2
                ),
                "min_celsius": round(
                    float(np.min(whole_animal_values)), 2
                ),
                "max_celsius": round(
                    float(np.max(whole_animal_values)), 2
                ),
                "std_celsius": round(
                    float(np.std(whole_animal_values)), 2
                )
            }

        return {
            "available": True,
            "unit": "celsius",
            "regions": results,
            "whole_animal": whole_animal
        }


# Singleton instance
animal_feature_extractor = AnimalFeatureExtractor()