import numpy as np
from sklearn.metrics import accuracy_score


def label_accuracies(
    y_true: np.ndarray, y_pred: np.ndarray, n_classes: int
) -> np.ndarray:
    """Determines the accuracy of each of the labels."""
    accuracies = []
    for label in range(n_classes):
        indices = y_true == label
        y_pred_filtered = y_pred[indices]
        y_true_filtered = y_true[indices]

        if len(y_true_filtered) == 0:
            accuracies.append(np.nan)
            continue
        accuracy = accuracy_score(y_pred_filtered, y_true_filtered)
        accuracies.append(accuracy)

    return np.array(accuracies)
