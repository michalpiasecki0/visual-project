import numpy as np


def match_descriptors(
    desc1: np.ndarray,
    desc2: np.ndarray,
    ratio_threshold: float = 0.8,
) -> list[tuple[int, int, float]]:
    """Find correspondences between two descriptor sets using the ratio test.

    desc1, desc2: (N, 128) and (M, 128) arrays.
    Returns list of (idx1, idx2, distance) for matches passing the ratio test.
    """
    if len(desc1) == 0 or len(desc2) == 0:
        return []

    # Squared L2 distances: ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a·b
    d1_sq = np.sum(desc1 ** 2, axis=1, keepdims=True)   # (N, 1)
    d2_sq = np.sum(desc2 ** 2, axis=1, keepdims=True)   # (M, 1)
    dists = d1_sq + d2_sq.T - 2 * (desc1 @ desc2.T)     # (N, M)
    dists = np.maximum(dists, 0.0)                       # numerical guard

    # For each descriptor in desc1 find the two closest in desc2
    sorted_idx = np.argpartition(dists, kth=min(1, dists.shape[1] - 1), axis=1)
    nn1_idx = sorted_idx[:, 0]
    nn2_idx = sorted_idx[:, 1] if dists.shape[1] > 1 else sorted_idx[:, 0]

    nn1_dist = np.sqrt(dists[np.arange(len(desc1)), nn1_idx])
    nn2_dist = np.sqrt(dists[np.arange(len(desc1)), nn2_idx])

    # Lowe's ratio test
    matches = []
    for i, (j, d1, d2) in enumerate(zip(nn1_idx, nn1_dist, nn2_dist)):
        if d2 < 1e-9:
            continue
        if d1 / d2 < ratio_threshold:
            matches.append((i, int(j), float(d1)))

    return matches


def select_top_matches(
    matches: list[tuple[int, int, float]],
    n: int = 50,
) -> list[tuple[int, int, float]]:
    """Return the n best matches sorted by ascending distance."""
    return sorted(matches, key=lambda m: m[2])[:n]
