import numpy as np
from src.sift import Keypoint


def draw_matches(
    img1: np.ndarray,
    kp1: list[Keypoint],
    img2: np.ndarray,
    kp2: list[Keypoint],
    matches: list[tuple[int, int, float]],
    title: str = "",
) -> None:
    """Display two images side by side with lines connecting matched keypoints."""
    ...


def plot_confusion_matrix(
    confusion: np.ndarray,
    class_names: list[str],
    title: str = "Confusion Matrix",
) -> None:
    """Display a labelled confusion matrix heatmap."""
    ...


def plot_keypoints(image: np.ndarray, keypoints: list[Keypoint], title: str = "") -> None:
    """Overlay detected keypoints on an image and display it."""
    ...
