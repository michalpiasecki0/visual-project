import numpy as np
import cv2

from src.constants import (
    SIFT_N_OCTAVES as _N_OCTAVES,
    SIFT_N_SCALES as _N_SCALES,
    SIFT_SIGMA_0 as _SIGMA_0,
    SIFT_ASSUMED_BLUR as _ASSUMED_BLUR,
    SIFT_CONTRAST_THRESHOLD as _CONTRAST_THRESHOLD,
    SIFT_EDGE_R as _EDGE_R,
    SIFT_MAX_ITER as _MAX_ITER,
)


class Keypoint:
    """Holds position, scale, and orientation of a detected keypoint."""

    def __init__(
        self,
        x: float,
        y: float,
        scale: float,
        orientation: float,
        octave: int = 0,
        scale_idx: int = 0,
    ):
        self.x = x
        self.y = y
        self.scale = scale
        self.orientation = orientation  # degrees
        self.octave = octave
        self.scale_idx = scale_idx


class SIFT:
    """SIFT feature extractor.

    use_opencv=True  -> delegates to cv2.SIFT_create (grade 3.0 baseline).
    use_opencv=False -> uses the custom implementation (grade 4.0+).
    """

    def __init__(self, use_opencv: bool = True):
        self.use_opencv = use_opencv

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # OpenCV path (grade 3.0)
    # ------------------------------------------------------------------

    def _extract_opencv(self, image: np.ndarray) -> tuple[list[Keypoint], np.ndarray]:
        detector = cv2.SIFT_create()
        cv_kps, descriptors = detector.detectAndCompute(image, None)

        if cv_kps is None or len(cv_kps) == 0:
            return [], np.empty((0, 128), dtype=np.float32)

        keypoints = [
            Keypoint(x=kp.pt[0], y=kp.pt[1], scale=kp.size, orientation=kp.angle)
            for kp in cv_kps
        ]
        return keypoints, descriptors

    # ------------------------------------------------------------------
    # Custom path (grade 4.0)
    # ------------------------------------------------------------------

    def _extract_custom(self, image: np.ndarray) -> tuple[list[Keypoint], np.ndarray]:
        gaussian_pyramid, dog_pyramid = self._build_scale_space(image)
        candidates = self._detect_extrema(dog_pyramid)
        keypoints = self._localize_keypoints(candidates, dog_pyramid)
        keypoints = self._compute_orientations(keypoints, gaussian_pyramid)
        descriptors = self._compute_descriptors(keypoints, gaussian_pyramid)
        return keypoints, descriptors

    # ------------------------------------------------------------------
    # Stage 1 — scale space
    # ------------------------------------------------------------------

    def _build_scale_space(
        self, image: np.ndarray
    ) -> tuple[list[list[np.ndarray]], list[list[np.ndarray]]]:
        """Build Gaussian pyramid and DoG pyramid.

        Returns (gaussian_pyramid, dog_pyramid).
        Each is a list of octaves; each octave is a list of images.
        """
        image = image.astype(np.float32) / 255.0

        # Upsample 2× (same as OpenCV): octave 0 operates on the doubled image.
        # After upsampling, the effective camera blur doubles to 2*_ASSUMED_BLUR.
        h, w = image.shape[:2]
        base = cv2.resize(image, (2 * w, 2 * h), interpolation=cv2.INTER_LINEAR)

        # Blur to reach sigma_0 from the (now doubled) assumed camera blur
        sigma_diff = np.sqrt(max(_SIGMA_0**2 - (2 * _ASSUMED_BLUR) ** 2, 0.01))
        base = cv2.GaussianBlur(base, (0, 0), sigmaX=sigma_diff)

        # Incremental sigmas within an octave: sigma_0, k*sigma_0, k^2*sigma_0, ...
        k = 2.0 ** (1.0 / _N_SCALES)
        sigmas = [_SIGMA_0 * (k**i) for i in range(_N_SCALES + 3)]

        gaussian_pyramid, dog_pyramid = [], []
        octave_base = base

        for _ in range(_N_OCTAVES):
            if min(octave_base.shape) < 4:
                break

            # Build s+3 blurred images for this octave
            octave_imgs = [octave_base]
            for i in range(1, _N_SCALES + 3):
                diff_sigma = np.sqrt(sigmas[i] ** 2 - sigmas[i - 1] ** 2)
                blurred = cv2.GaussianBlur(octave_imgs[-1], (0, 0), sigmaX=diff_sigma)
                octave_imgs.append(blurred)

            gaussian_pyramid.append(octave_imgs)
            dog_pyramid.append(
                [
                    octave_imgs[i + 1] - octave_imgs[i]
                    for i in range(len(octave_imgs) - 1)
                ]
            )

            # Downsample the image at index _N_SCALES to seed next octave
            # (it has sigma = 2*sigma_0, so halving its size gives sigma_0 again)
            seed = octave_imgs[_N_SCALES]
            next_h, next_w = seed.shape[0] // 2, seed.shape[1] // 2
            octave_base = cv2.resize(
                seed, (next_w, next_h), interpolation=cv2.INTER_NEAREST
            )

        return gaussian_pyramid, dog_pyramid

    # ------------------------------------------------------------------
    # Stage 2 — extrema detection
    # ------------------------------------------------------------------

    def _detect_extrema(
        self, dog_pyramid: list[list[np.ndarray]]
    ) -> list[tuple[int, int, int, int]]:
        """Find candidate keypoints as extrema in DoG space.

        Returns list of (octave, scale, row, col) tuples.
        """
        candidates = []
        pre_threshold = 0.5 * _CONTRAST_THRESHOLD / _N_SCALES

        for oct_idx, dog_oct in enumerate(dog_pyramid):
            # Extrema can only be detected at interior scale levels
            for s in range(1, len(dog_oct) - 1):
                prev, curr, next_ = dog_oct[s - 1], dog_oct[s], dog_oct[s + 1]
                h, w = curr.shape

                # Quick amplitude filter before the expensive neighbour check
                above = np.abs(curr) > pre_threshold

                # Vectorised 26-neighbour comparison:
                # for each pixel, check all offsets in {-1,0,1}^3 except (0,0,0)
                is_max = above.copy()
                is_min = above.copy()

                for plane in (prev, curr, next_):
                    padded = np.pad(plane, 1, mode="edge")
                    for di in range(3):
                        for dj in range(3):
                            if plane is curr and di == 1 and dj == 1:
                                continue  # skip center pixel
                            nb = padded[di : di + h, dj : dj + w]
                            is_max &= curr >= nb
                            is_min &= curr <= nb

                extrema = is_max | is_min
                # Discard 1-pixel image border
                extrema[[0, -1], :] = False
                extrema[:, [0, -1]] = False

                for r, c in zip(*np.where(extrema)):
                    candidates.append((oct_idx, s, int(r), int(c)))

        return candidates

    # ------------------------------------------------------------------
    # Stage 3 — sub-pixel localisation + filtering
    # ------------------------------------------------------------------

    def _localize_keypoints(
        self,
        candidates: list[tuple[int, int, int, int]],
        dog_pyramid: list[list[np.ndarray]],
    ) -> list[Keypoint]:
        """Sub-pixel localization via Taylor expansion; apply contrast and edge filters.

        Returns refined keypoints with scale assigned.
        """
        keypoints = []
        k = 2.0 ** (1.0 / _N_SCALES)
        contrast_thresh = _CONTRAST_THRESHOLD / _N_SCALES
        edge_thresh = (_EDGE_R + 1) ** 2 / _EDGE_R

        for oct_idx, s_init, r_init, c_init in candidates:
            dog_oct = dog_pyramid[oct_idx]
            scale_factor = 2 ** (oct_idx - 1)  # octave 0 is 2× image → factor 0.5
            r, c, s = r_init, c_init, s_init
            offset = np.zeros(3)
            converged = False

            for _ in range(_MAX_ITER):
                if s < 1 or s >= len(dog_oct) - 1:
                    break
                prev, curr, next_ = dog_oct[s - 1], dog_oct[s], dog_oct[s + 1]
                h, w = curr.shape
                if r < 1 or r >= h - 1 or c < 1 or c >= w - 1:
                    break

                # First-order derivatives (finite differences)
                dx = 0.5 * (curr[r, c + 1] - curr[r, c - 1])
                dy = 0.5 * (curr[r + 1, c] - curr[r - 1, c])
                ds = 0.5 * (next_[r, c] - prev[r, c])
                g = np.array([dx, dy, ds])

                # 3-D Hessian
                dxx = curr[r, c + 1] + curr[r, c - 1] - 2 * curr[r, c]
                dyy = curr[r + 1, c] + curr[r - 1, c] - 2 * curr[r, c]
                dss = next_[r, c] + prev[r, c] - 2 * curr[r, c]
                dxy = 0.25 * (
                    curr[r + 1, c + 1]
                    - curr[r + 1, c - 1]
                    - curr[r - 1, c + 1]
                    + curr[r - 1, c - 1]
                )
                dxs = 0.25 * (
                    next_[r, c + 1] - next_[r, c - 1] - prev[r, c + 1] + prev[r, c - 1]
                )
                dys = 0.25 * (
                    next_[r + 1, c] - next_[r - 1, c] - prev[r + 1, c] + prev[r - 1, c]
                )
                H = np.array([[dxx, dxy, dxs], [dxy, dyy, dys], [dxs, dys, dss]])

                try:
                    offset = -np.linalg.inv(H) @ g
                except np.linalg.LinAlgError:
                    break

                if np.all(np.abs(offset) < 0.5):
                    converged = True
                    break

                # Move to the neighbour cell that the offset points to
                c += int(np.round(offset[0]))
                r += int(np.round(offset[1]))
                s += int(np.round(offset[2]))

            if not converged:
                continue
            if s < 1 or s >= len(dog_oct) - 1:
                continue

            prev, curr, next_ = dog_oct[s - 1], dog_oct[s], dog_oct[s + 1]
            h, w = curr.shape
            if r < 1 or r >= h - 1 or c < 1 or c >= w - 1:
                continue

            # Contrast check: D(x̂) = D + ½ g^T offset
            dx = 0.5 * (curr[r, c + 1] - curr[r, c - 1])
            dy = 0.5 * (curr[r + 1, c] - curr[r - 1, c])
            ds = 0.5 * (next_[r, c] - prev[r, c])
            g = np.array([dx, dy, ds])
            val = abs(float(curr[r, c]) + 0.5 * g @ offset)
            if val < contrast_thresh:
                continue

            # Edge check: Tr(H_2d)^2 / Det(H_2d) < (r+1)^2 / r
            dxx = curr[r, c + 1] + curr[r, c - 1] - 2 * curr[r, c]
            dyy = curr[r + 1, c] + curr[r - 1, c] - 2 * curr[r, c]
            dxy = 0.25 * (
                curr[r + 1, c + 1]
                - curr[r + 1, c - 1]
                - curr[r - 1, c + 1]
                + curr[r - 1, c - 1]
            )
            tr = dxx + dyy
            det = dxx * dyy - dxy**2
            if det <= 0 or tr**2 / det >= edge_thresh:
                continue

            # Convert position back to original image coordinates
            x_kp = (c + offset[0]) * scale_factor
            y_kp = (r + offset[1]) * scale_factor
            sigma = _SIGMA_0 * (k ** (s + float(offset[2]))) * scale_factor

            keypoints.append(
                Keypoint(
                    x=x_kp,
                    y=y_kp,
                    scale=sigma,
                    orientation=0.0,
                    octave=oct_idx,
                    scale_idx=s,
                )
            )

        return keypoints

    # ------------------------------------------------------------------
    # Stage 4 — orientation assignment
    # ------------------------------------------------------------------

    def _compute_orientations(
        self,
        keypoints: list[Keypoint],
        gaussian_pyramid: list[list[np.ndarray]],
    ) -> list[Keypoint]:
        """Assign dominant orientation(s) from a 36-bin gradient histogram.

        May expand the keypoint list when multiple dominant orientations exist.
        """
        result = []
        N_BINS = 36

        for kp in keypoints:
            img = gaussian_pyramid[kp.octave][kp.scale_idx]
            h, w = img.shape
            scale_factor = 2 ** (kp.octave - 1)  # octave 0 is 2× image → factor 0.5

            # Keypoint position in octave-space coordinates
            x = kp.x / scale_factor
            y = kp.y / scale_factor
            sigma = kp.scale / scale_factor

            radius = int(round(3 * 1.5 * sigma))
            cy, cx = int(round(y)), int(round(x))
            y0 = max(cy - radius, 1)
            y1 = min(cy + radius + 1, h - 1)
            x0 = max(cx - radius, 1)
            x1 = min(cx + radius + 1, w - 1)
            if y1 <= y0 or x1 <= x0:
                continue

            # Compute image gradients in the region via cv2.cartToPolar
            patch = img[y0 - 1 : y1 + 1, x0 - 1 : x1 + 1].astype(np.float32)
            gx = patch[1:-1, 2:] - patch[1:-1, :-2]
            gy = patch[2:, 1:-1] - patch[:-2, 1:-1]
            mag, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)

            # Gaussian weighting centred on the keypoint
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            weights = np.exp(
                -((xx - x) ** 2 + (yy - y) ** 2) / (2 * (1.5 * sigma) ** 2)
            )

            # Accumulate weighted magnitudes into 36-bin histogram
            bin_idx = (angle * N_BINS / 360.0).astype(int) % N_BINS
            histogram = np.zeros(N_BINS, dtype=np.float32)
            np.add.at(histogram, bin_idx.ravel(), (weights * mag).ravel())

            # Smooth histogram 3× with a [1/3, 1/3, 1/3] circular kernel
            kernel = np.ones(3) / 3.0
            for _ in range(3):
                histogram = np.convolve(np.tile(histogram, 3), kernel, mode="same")[
                    N_BINS : 2 * N_BINS
                ]

            peak = histogram.max()
            if peak < 1e-9:
                continue

            # Emit one keypoint per local-maximum bin that is ≥ 80 % of the global peak
            for b in range(N_BINS):
                prev_v = histogram[(b - 1) % N_BINS]
                next_v = histogram[(b + 1) % N_BINS]
                # Must be a local maximum AND above the 80 % threshold
                if (
                    histogram[b] < 0.8 * peak
                    or histogram[b] <= prev_v
                    or histogram[b] <= next_v
                ):
                    continue
                denom = prev_v - 2 * histogram[b] + next_v
                refined = b + (
                    0.5 * (prev_v - next_v) / denom if abs(denom) > 1e-9 else 0
                )
                orientation = (refined * 360.0 / N_BINS) % 360.0
                result.append(
                    Keypoint(
                        x=kp.x,
                        y=kp.y,
                        scale=kp.scale,
                        orientation=orientation,
                        octave=kp.octave,
                        scale_idx=kp.scale_idx,
                    )
                )

        return result

    # ------------------------------------------------------------------
    # Stage 5 — descriptor computation
    # ------------------------------------------------------------------

    def _compute_descriptors(
        self,
        keypoints: list[Keypoint],
        gaussian_pyramid: list[list[np.ndarray]],
    ) -> np.ndarray:
        """Build 128-d descriptor vectors from a 16x16 oriented gradient grid.

        Returns array of shape (N, 128), L2-normalised and clipped.
        """
        N_HIST = 4  # 4×4 histogram grid
        N_ORI = 8  # 8 orientation bins per cell
        MAX_VAL = 0.2  # clipping threshold after first normalisation
        DESC_SIZE = N_HIST * N_HIST * N_ORI  # 128

        descriptors = []

        for kp in keypoints:
            img = gaussian_pyramid[kp.octave][kp.scale_idx]
            h, w = img.shape
            scale_factor = 2 ** (kp.octave - 1)  # octave 0 is 2× image → factor 0.5

            x = kp.x / scale_factor
            y = kp.y / scale_factor
            sigma = kp.scale / scale_factor
            cos_a = np.cos(np.radians(kp.orientation))
            sin_a = np.sin(np.radians(kp.orientation))

            # Each histogram cell spans `sigma` pixels; descriptor covers N_HIST cells
            cell_width = sigma
            half = N_HIST / 2.0
            radius = int(round(cell_width * half * np.sqrt(2) * (N_HIST + 1) / N_HIST))

            # Bounding box for gradient extraction (with 1-pixel border)
            y0 = max(int(y) - radius - 1, 1)
            y1 = min(int(y) + radius + 2, h - 1)
            x0 = max(int(x) - radius - 1, 1)
            x1 = min(int(x) + radius + 2, w - 1)
            if y1 <= y0 or x1 <= x0:
                descriptors.append(np.zeros(DESC_SIZE, dtype=np.float32))
                continue

            # Gradients via cv2.cartToPolar
            patch = img[y0 - 1 : y1 + 1, x0 - 1 : x1 + 1].astype(np.float32)
            gx = patch[1:-1, 2:] - patch[1:-1, :-2]
            gy = patch[2:, 1:-1] - patch[:-2, 1:-1]
            mag, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)

            # Pixel coordinates in the patch
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)

            # Offset from keypoint centre
            dx = xx - x
            dy = yy - y

            # Rotate offsets into keypoint frame
            xi = dx * cos_a + dy * sin_a  # column direction
            yi = -dx * sin_a + dy * cos_a  # row direction

            # Continuous bin coordinates in descriptor grid
            r_hist = yi / cell_width + half - 0.5  # [0, N_HIST)
            c_hist = xi / cell_width + half - 0.5  # [0, N_HIST)
            o_hist = ((angle - kp.orientation) % 360) * N_ORI / 360.0  # [0, N_ORI)

            # Gaussian weight (sigma = half descriptor width in cell units)
            weight = np.exp(-(xi**2 + yi**2) / (2 * (cell_width * half) ** 2))
            weighted_mag = (mag * weight).ravel().astype(np.float64)

            r_hist = r_hist.ravel()
            c_hist = c_hist.ravel()
            o_hist = o_hist.ravel()

            # Trilinear interpolation into the 4×4×8 descriptor histogram
            desc = np.zeros(DESC_SIZE, dtype=np.float64)

            r0 = np.floor(r_hist).astype(int)
            c0 = np.floor(c_hist).astype(int)
            o0 = np.floor(o_hist).astype(int) % N_ORI

            dr = r_hist - r0
            dc = c_hist - c0
            do_ = o_hist - np.floor(o_hist)

            for dr_off, wr in ((0, 1 - dr), (1, dr)):
                ri = r0 + dr_off
                valid_r = (ri >= 0) & (ri < N_HIST)
                for dc_off, wc in ((0, 1 - dc), (1, dc)):
                    ci = c0 + dc_off
                    valid_c = (ci >= 0) & (ci < N_HIST)
                    for do_off, wo in ((0, 1 - do_), (1, do_)):
                        oi = (o0 + do_off) % N_ORI
                        valid = valid_r & valid_c
                        hist_idx = (ri * N_HIST + ci) * N_ORI + oi
                        contrib = weighted_mag * wr * wc * wo
                        np.add.at(desc, hist_idx[valid], contrib[valid])

            desc = desc.astype(np.float32)

            # L2-normalise → clip → re-normalise
            norm = np.linalg.norm(desc)
            if norm > 0:
                desc /= norm
            np.clip(desc, 0, MAX_VAL, out=desc)
            norm = np.linalg.norm(desc)
            if norm > 0:
                desc /= norm

            descriptors.append(desc)

        if not descriptors:
            return np.empty((0, 128), dtype=np.float32)
        return np.array(descriptors, dtype=np.float32)
