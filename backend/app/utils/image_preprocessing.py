
import cv2
import numpy as np


def enhance_thermal_image(image):
    """
    Thermal image enhancement.

    - Denoising
    - CLAHE contrast enhancement
    - Gamma correction
    - Safe handling of 3-channel images
    """

    if image is None:
        raise ValueError("Input image is None")

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    gray = cv2.normalize(
        gray,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    denoised = cv2.fastNlMeansDenoising(
        gray,
        None,
        h=7,
        templateWindowSize=7,
        searchWindowSize=21
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(denoised)

    enhanced_bgr = cv2.cvtColor(
        enhanced,
        cv2.COLOR_GRAY2BGR
    )

    return enhanced_bgr


def letterbox_image(image, target_size=640, color=(114, 114, 114)):
    """
    Resize without distorting the aspect ratio.
    Pads the image to a square.

    Returns:
        padded_image
        scale
        padding (left, top)
    """

    if image is None:
        raise ValueError("Input image is None")

    height, width = image.shape[:2]

    scale = min(
        target_size / width,
        target_size / height
    )

    new_width = int(round(width * scale))
    new_height = int(round(height * scale))

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_LINEAR
    )

    pad_x = target_size - new_width
    pad_y = target_size - new_height

    left = pad_x // 2
    right = pad_x - left

    top = pad_y // 2
    bottom = pad_y - top

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=color
    )

    return padded, scale, (left, top)


def preprocess_thermal_frame(image, target_size=640):
    """
    Complete preprocessing pipeline.

    Returns:
        processed image
        original image
    """

    enhanced = enhance_thermal_image(image)

    processed, scale, padding = letterbox_image(
        enhanced,
        target_size
    )

    return {
        "image": processed,
        "original": image,
        "scale": scale,
        "padding": padding,
        "original_shape": image.shape[:2]
    }
