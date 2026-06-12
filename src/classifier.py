import numpy as np
import joblib
from pathlib import Path
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix

from src.constants import SVM_KERNEL, SVM_C, SVM_GAMMA


def train_svm(
    X_train: np.ndarray,
    y_train: list[int],
    kernel: str = SVM_KERNEL,
    C: float = SVM_C,
    gamma: str = SVM_GAMMA,
) -> SVC:
    """Train an SVM classifier on BoF-encoded training features.

    Returns a fitted sklearn SVC instance.
    """
    model = SVC(kernel=kernel, C=C, gamma=gamma, random_state=42)
    model.fit(X_train, y_train)
    return model


def evaluate(
    model: SVC,
    X_test: np.ndarray,
    y_test: list[int],
    class_names: list[str],
) -> dict:
    """Run model on X_test and return a results dict with accuracy and confusion matrix."""
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(class_names))))
    return {
        "accuracy": acc,
        "confusion_matrix": cm,
        "y_pred": y_pred,
        "y_test": y_test,
        "class_names": class_names,
    }


def save_model(model: SVC, path: str | Path) -> None:
    """Persist a fitted SVC to disk using joblib."""
    joblib.dump(model, path)


def load_model(path: str | Path) -> SVC:
    """Load a previously saved SVC from disk."""
    return joblib.load(path)
