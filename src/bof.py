import numpy as np
from sklearn.cluster import KMeans


class BoF:
    """Bag of Features model: vocabulary construction and image encoding."""

    def __init__(self, vocab_size: int = 200, seed: int = 42):
        self.vocab_size = vocab_size
        self.seed = seed
        self.vocabulary: np.ndarray | None = None  # shape (vocab_size, 128)

    def build_vocabulary(self, descriptors: list[np.ndarray]) -> np.ndarray:
        """Cluster all descriptors with k-means to form a visual vocabulary.

        descriptors: list of per-image descriptor arrays, each (N_i, 128).
        Returns cluster centres of shape (vocab_size, 128) and stores them in self.vocabulary.
        """
        all_descriptors = np.vstack([d for d in descriptors if len(d) > 0])

        kmeans = KMeans(
            n_clusters=self.vocab_size, random_state=self.seed, n_init="auto"
        )
        kmeans.fit(all_descriptors)

        self.vocabulary = kmeans.cluster_centers_
        return self.vocabulary

    def encode_image(self, descriptors: np.ndarray) -> np.ndarray:
        """Represent a single image as a normalised histogram over visual words.

        descriptors: (N, 128) array for one image.
        Returns 1-d array of length vocab_size (L1-normalised).
        """
        if self.vocabulary is None:
            raise RuntimeError("Vocabulary not built. Call build_vocabulary first.")

        if len(descriptors) == 0:
            return np.zeros(self.vocab_size, dtype=np.float32)

        # Assign each descriptor to its nearest visual word via squared L2 distance.
        # Using the identity ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a·b for efficiency.
        desc_sq = np.sum(descriptors**2, axis=1, keepdims=True)  # (N, 1)
        vocab_sq = np.sum(self.vocabulary**2, axis=1, keepdims=True)  # (vocab_size, 1)
        dists = (
            desc_sq + vocab_sq.T - 2 * (descriptors @ self.vocabulary.T)
        )  # (N, vocab_size)
        word_ids = np.argmin(dists, axis=1)

        histogram = np.bincount(word_ids, minlength=self.vocab_size).astype(np.float32)
        total = histogram.sum()
        if total > 0:
            histogram /= total
        return histogram

    def encode_images(self, descriptors: list[np.ndarray]) -> np.ndarray:
        """Encode a list of images; returns (n_images, vocab_size) feature matrix."""
        return np.vstack([self.encode_image(d) for d in descriptors])
