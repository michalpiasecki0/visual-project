import numpy as np
from src.sift import Keypoint


def match_descriptors(
    desc1: np.ndarray,
    desc2: np.ndarray,
    ratio_threshold: float = 0.8,
) -> list[tuple[int, int, float]]:
    """Find correspondences between two descriptor sets using the ratio test.

    desc1, desc2: (N, 128) and (M, 128) arrays.
    Returns list of (idx1, idx2, distance) for matches passing the ratio test.
    """
    ...


def select_top_matches(
    matches: list[tuple[int, int, float]],
    n: int = 50,
) -> list[tuple[int, int, float]]:
    """Return the n best matches sorted by ascending distance."""
    ...
