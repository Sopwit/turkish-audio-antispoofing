"""Classification metrics used by Turkish model evaluation."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def equal_error_rate(labels: np.ndarray, scores: np.ndarray) -> float:
    """Return the equal-error rate for positive-class scores."""
    false_positive_rate, true_positive_rate, _ = roc_curve(labels, scores)
    false_negative_rate = 1.0 - true_positive_rate
    difference = false_positive_rate - false_negative_rate
    exact = np.flatnonzero(np.isclose(difference, 0.0))
    if len(exact):
        return float(false_positive_rate[exact[0]])
    crossing = np.where(np.diff(np.sign(difference)))[0]
    if not len(crossing):
        return float(np.min(np.maximum(false_positive_rate, false_negative_rate)))
    index = crossing[0]
    step = -difference[index] / (difference[index + 1] - difference[index])
    return float(false_positive_rate[index] + step * (false_positive_rate[index + 1] - false_positive_rate[index]))


def classification_metrics(labels: list[int], scores: list[float], threshold: float = 0.5) -> dict:
    """Calculate threshold and ranking metrics for binary predictions.

    Note (positive class convention):
        ``label=1`` denotes *bona fide* (real) speech and ``label=0`` denotes
        *spoof* (synthetic) speech. Therefore ``precision``, ``recall``, and
        ``f1`` measure recognition of the real class, NOT spoof detection rate.
        Report spoof-class recall (1 - false-negative rate on spoof / miss rate)
        and bona fide false-alarm rate explicitly alongside these values.
    """
    labels_array = np.asarray(labels, dtype=np.int64)
    scores_array = np.asarray(scores, dtype=np.float64)
    predictions = (scores_array >= threshold).astype(np.int64)
    if set(labels_array.tolist()) != {0, 1}:
        raise ValueError("Metrics require both binary labels 0 and 1")
    cm = confusion_matrix(labels_array, predictions, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    spoof_total = tn + fp
    real_total = fn + tp
    return {
        "positive_class": "real (label=1)",
        "roc_auc": float(roc_auc_score(labels_array, scores_array)),
        "eer": equal_error_rate(labels_array, scores_array),
        "f1": float(f1_score(labels_array, predictions, zero_division=0)),
        "precision": float(precision_score(labels_array, predictions, zero_division=0)),
        "recall": float(recall_score(labels_array, predictions, zero_division=0)),
        "spoof_recall": float(tn / spoof_total) if spoof_total else 0.0,
        "spoof_miss_rate": float(fp / spoof_total) if spoof_total else 0.0,
        "real_false_alarm_rate": float(fn / real_total) if real_total else 0.0,
        "balanced_accuracy": float(balanced_accuracy_score(labels_array, predictions)),
        "confusion_matrix": cm.tolist(),
    }
