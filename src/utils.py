import numpy as np
import cv2


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR or RGB uint8 image to a grayscale float64 image in [0, 1]."""
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    return gray.astype(np.float64) / 255.0


def resize_max_side(image: np.ndarray, max_side: int = 800) -> np.ndarray:
    """Resize image so its longest side equals max_side; preserve aspect ratio."""
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image
    scale = max_side / longest
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
