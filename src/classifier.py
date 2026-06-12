import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix


def train_svm(
    X_train: np.ndarray,
    y_train: list[int],
    kernel: str = "rbf",
    C: float = 1.0,
    gamma: str = "scale",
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
