import numpy as np
import cv2


class Keypoint:
    """Holds position, scale, and orientation of a detected keypoint."""

    def __init__(self, x: float, y: float, scale: float, orientation: float):
        self.x = x
        self.y = y
        self.scale = scale
        self.orientation = orientation  # degrees


class SIFT:
    """SIFT feature extractor.

    use_opencv=True  -> delegates to cv2.SIFT_create (grade 3.0 baseline).
    use_opencv=False -> uses the custom implementation (grade 4.0+).
    """

    def __init__(self, use_opencv: bool = True):
        self.use_opencv = use_opencv

    def extract_descriptors(
        self, image: np.ndarray
    ) -> tuple[list[Keypoint], np.ndarray]:
        """Detect keypoints and compute 128-d descriptors for a single image.

        Returns (keypoints, descriptors) where descriptors has shape (N, 128).
        Returns ([], empty array) if no keypoints are found.
        """
        if self.use_opencv:
            return self._extract_opencv(image)
        return self._extract_custom(image)

    def _extract_opencv(
        self, image: np.ndarray
    ) -> tuple[list[Keypoint], np.ndarray]:
        detector = cv2.SIFT_create()
        cv_kps, descriptors = detector.detectAndCompute(image, None)

        if cv_kps is None or len(cv_kps) == 0:
            return [], np.empty((0, 128), dtype=np.float32)

        keypoints = [
            Keypoint(x=kp.pt[0], y=kp.pt[1], scale=kp.size, orientation=kp.angle)
            for kp in cv_kps
        ]
        return keypoints, descriptors

    def _extract_custom(
        self, image: np.ndarray
    ) -> tuple[list[Keypoint], np.ndarray]:
        gaussian_pyramid, dog_pyramid = self._build_scale_space(image)
        candidates = self._detect_extrema(dog_pyramid)
        keypoints = self._localize_keypoints(candidates, dog_pyramid)
        keypoints = self._compute_orientations(keypoints, gaussian_pyramid)
        descriptors = self._compute_descriptors(keypoints, gaussian_pyramid)
        return keypoints, descriptors

    # --- internal stages used by the custom implementation (grade 4.0) ---

    def _build_scale_space(
        self, image: np.ndarray
    ) -> tuple[list[list[np.ndarray]], list[list[np.ndarray]]]:
        """Build Gaussian pyramid and DoG pyramid.

        Returns (gaussian_pyramid, dog_pyramid).
        Each is a list of octaves; each octave is a list of images.
        """
        ...

    def _detect_extrema(
        self, dog_pyramid: list[list[np.ndarray]]
    ) -> list[tuple[int, int, int, int]]:
        """Find candidate keypoints as extrema in DoG space.

        Returns list of (octave, scale, row, col) tuples.
        """
        ...

    def _localize_keypoints(
        self,
        candidates: list[tuple[int, int, int, int]],
        dog_pyramid: list[list[np.ndarray]],
    ) -> list[Keypoint]:
        """Sub-pixel localization via Taylor expansion; apply contrast and edge filters.

        Returns refined keypoints with scale assigned.
        """
        ...

    def _compute_orientations(
        self,
        keypoints: list[Keypoint],
        gaussian_pyramid: list[list[np.ndarray]],
    ) -> list[Keypoint]:
        """Assign dominant orientation(s) from a 36-bin gradient histogram.

        May expand the keypoint list when multiple dominant orientations exist.
        """
        ...

    def _compute_descriptors(
        self,
        keypoints: list[Keypoint],
        gaussian_pyramid: list[list[np.ndarray]],
    ) -> np.ndarray:
        """Build 128-d descriptor vectors from a 16x16 oriented gradient grid.

        Returns array of shape (N, 128), L2-normalised and clipped.
        """
        ...
