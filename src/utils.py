import numpy as np


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR or RGB uint8 image to a grayscale float64 image in [0, 1]."""
    ...


def resize_max_side(image: np.ndarray, max_side: int = 800) -> np.ndarray:
    """Resize image so its longest side equals max_side; preserve aspect ratio."""
    ...
