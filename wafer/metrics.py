"""The scores reported for every model."""
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, recall_score

from wafer import config


def score(y_true, y_pred):
    labels = list(range(len(config.CLASSES)))
    return {
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "recall": dict(zip(config.CLASSES,
                           recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0))),
        "confusion": confusion_matrix(y_true, y_pred, labels=labels),
    }
