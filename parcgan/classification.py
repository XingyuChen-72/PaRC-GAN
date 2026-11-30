"""Classification metrics for supplied predictions; no model training."""
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


def classification_metrics(labels, predictions, num_classes):
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    if labels.ndim != 1 or labels.shape != predictions.shape or not labels.size:
        raise ValueError("nonempty aligned one-dimensional class indices required")
    if num_classes < 2 or not np.isin(labels, np.arange(num_classes)).all() or not np.isin(predictions, np.arange(num_classes)).all():
        raise ValueError("class indices must belong to the declared class set")
    kwargs = dict(labels=np.arange(num_classes), average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(labels, predictions)),
            "macro_f1": float(f1_score(labels, predictions, **kwargs)),
            "macro_precision": float(precision_score(labels, predictions, **kwargs)),
            "macro_recall": float(recall_score(labels, predictions, **kwargs)),
            "confusion_matrix": confusion_matrix(labels, predictions, labels=np.arange(num_classes)).tolist()}
