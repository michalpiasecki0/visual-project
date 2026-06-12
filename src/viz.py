import numpy as np
import matplotlib.pyplot as plt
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
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    h = max(h1, h2)
    canvas = np.zeros((h, w1 + w2), dtype=np.uint8)
    canvas[:h1, :w1] = img1
    canvas[:h2, w1:] = img2

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.imshow(canvas, cmap="gray")

    for idx1, idx2, _ in matches:
        x1, y1 = kp1[idx1].x, kp1[idx1].y
        x2, y2 = kp2[idx2].x + w1, kp2[idx2].y
        ax.plot([x1, x2], [y1, y2], linewidth=0.7, alpha=0.7)
        ax.plot(x1, y1, "r.", markersize=3)
        ax.plot(x2, y2, "r.", markersize=3)

    ax.axis("off")
    if title:
        ax.set_title(title)
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(
    confusion: np.ndarray,
    class_names: list[str],
    title: str = "Confusion Matrix",
) -> None:
    """Display a labelled confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(len(class_names) + 2, len(class_names) + 2))
    im = ax.imshow(confusion, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    thresh = confusion.max() / 2
    for i in range(confusion.shape[0]):
        for j in range(confusion.shape[1]):
            ax.text(
                j,
                i,
                str(confusion[i, j]),
                ha="center",
                va="center",
                color="white" if confusion[i, j] > thresh else "black",
            )

    plt.tight_layout()
    plt.show()


def plot_keypoints(
    image: np.ndarray, keypoints: list[Keypoint], title: str = ""
) -> None:
    """Overlay detected keypoints on an image and display it."""
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(image, cmap="gray")
    xs = [kp.x for kp in keypoints]
    ys = [kp.y for kp in keypoints]
    ax.scatter(xs, ys, s=10, c="red", linewidths=0.5)
    ax.axis("off")
    if title:
        ax.set_title(title)
    else:
        ax.set_title(f"{len(keypoints)} keypoints")
    plt.tight_layout()
    plt.show()
