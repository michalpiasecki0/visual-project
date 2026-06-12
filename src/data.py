import numpy as np
import cv2
from pathlib import Path
from typing import Optional


DATA_ROOT = Path("data/caltech-101/101_ObjectCategories")


def list_classes(root: Path = DATA_ROOT) -> list[str]:
    """Return sorted list of class names found in root."""
    return sorted(p.name for p in root.iterdir() if p.is_dir())


def load_dataset(
    root: Path = DATA_ROOT,
    classes: Optional[list[str]] = None,
    train_ratio: float = 0.8,
    max_per_class: Optional[int] = None,
    seed: int = 42,
) -> tuple[list[np.ndarray], list[int], list[np.ndarray], list[int], list[str]]:
    """Load images from root, split into train/test sets.

    Returns (X_train, y_train, X_test, y_test, class_names).
    Images are returned as grayscale uint8 arrays.
    If classes is None, all subdirectories are loaded.
    """
    rng = np.random.default_rng(seed)

    if classes is None:
        classes = list_classes(root)

    X_train, y_train = [], []
    X_test, y_test = [], []

    for label, class_name in enumerate(classes):
        class_dir = root / class_name
        image_paths = sorted(class_dir.glob("*.jpg"))

        if max_per_class is not None:
            image_paths = image_paths[:max_per_class]

        indices = np.arange(len(image_paths))
        rng.shuffle(indices)
        split = int(len(indices) * train_ratio)
        train_idx, test_idx = indices[:split], indices[split:]

        for idx in train_idx:
            img = cv2.imread(str(image_paths[idx]), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                X_train.append(img)
                y_train.append(label)

        for idx in test_idx:
            img = cv2.imread(str(image_paths[idx]), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                X_test.append(img)
                y_test.append(label)

    return X_train, y_train, X_test, y_test, classes
