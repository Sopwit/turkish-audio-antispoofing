"""Classification and calibration metrics used by Turkish model evaluation."""

from __future__ import annotations

import math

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


def _validate_binary_arrays(labels, values, *, require_unit_interval: bool = False) -> tuple[np.ndarray, np.ndarray]:
    labels_arr = np.asarray(labels, dtype=np.int64)
    values_arr = np.asarray(values, dtype=np.float64)
    if labels_arr.ndim != 1 or values_arr.ndim != 1 or labels_arr.size == 0:
        raise ValueError("Labels and scores must be non-empty 1D sequences")
    if labels_arr.shape != values_arr.shape:
        raise ValueError("Labels and scores must have the same length")
    if not np.all(np.isin(labels_arr, (0, 1))):
        raise ValueError("Binary labels must only contain 0 and 1")
    if not np.all(np.isfinite(values_arr)):
        raise ValueError("Scores must be finite")
    if require_unit_interval and (np.any(values_arr < 0.0) or np.any(values_arr > 1.0)):
        raise ValueError("Probabilities must lie in [0, 1]")
    return labels_arr, values_arr


def brier_score(labels, probs) -> float:
    """Return the Brier score for binary probabilities (label=1 real, label=0 spoof)."""
    labels_arr, probs_arr = _validate_binary_arrays(labels, probs, require_unit_interval=True)
    return float(np.mean((probs_arr - labels_arr.astype(np.float64)) ** 2))


def expected_calibration_error(labels, probs, n_bins: int = 10) -> float:
    """Return equal-width Expected Calibration Error (ECE) on [0, 1]."""
    if type(n_bins) is not int or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")
    labels_arr, probs_arr = _validate_binary_arrays(labels, probs, require_unit_interval=True)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = labels_arr.size
    ece = 0.0
    for idx in range(n_bins):
        low, high = edges[idx], edges[idx + 1]
        if idx == 0:
            mask = (probs_arr >= low) & (probs_arr <= high)
        else:
            mask = (probs_arr > low) & (probs_arr <= high)
        count = int(np.sum(mask))
        if count:
            avg_conf = float(np.mean(probs_arr[mask]))
            avg_acc = float(np.mean(labels_arr[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def min_dcf(
    labels,
    genuine_scores,
    p_spoof: float = 0.05,
    c_miss: float = 10.0,
    c_fa: float = 1.0,
) -> float:
    """Return normalized minimum Detection Cost Function (minDCF) in [0, 1].

    Label & score convention:
        - ``label=1`` denotes *bona fide* (real) speech; ``label=0`` denotes
          *spoof* (synthetic) speech.
        - ``genuine_scores`` are higher for more real speech (e.g. genuine
          softmax probability or genuine-vs-spoof LLR).
        - At threshold ``tau``, clips with ``genuine_score >= tau`` are accepted
          as real and clips with ``genuine_score < tau`` are flagged as spoof.
        - ``P_miss_spoof(tau)`` is the fraction of spoofs (``label=0``) missed
          (accepted as real, ``score >= tau``), weighted by ``c_miss * p_spoof``.
        - ``P_fa_real(tau)`` is the fraction of real clips (``label=1``)
          falsely alarmed as spoof (``score < tau``), weighted by
          ``c_fa * (1 - p_spoof)``.
        - Normalized by ``min(c_miss * p_spoof, c_fa * (1 - p_spoof))``.
    """
    if not (isinstance(p_spoof, (int, float)) and not isinstance(p_spoof, bool) and 0.0 < p_spoof < 1.0):
        raise ValueError("p_spoof must be strictly between 0 and 1")
    if not (isinstance(c_miss, (int, float)) and not isinstance(c_miss, bool) and c_miss > 0.0 and math.isfinite(c_miss)):
        raise ValueError("c_miss must be a positive finite number")
    if not (isinstance(c_fa, (int, float)) and not isinstance(c_fa, bool) and c_fa > 0.0 and math.isfinite(c_fa)):
        raise ValueError("c_fa must be a positive finite number")

    labels_arr, scores_arr = _validate_binary_arrays(labels, genuine_scores, require_unit_interval=False)
    n_real = int(np.sum(labels_arr == 1))
    n_spoof = int(np.sum(labels_arr == 0))
    if n_real == 0 or n_spoof == 0:
        raise ValueError("min_dcf requires both binary labels 0 and 1")

    order = np.argsort(-scores_arr, kind="mergesort")
    sorted_scores = scores_arr[order]
    sorted_labels = labels_arr[order]

    distinct_idx = np.concatenate((np.flatnonzero(np.diff(sorted_scores)), [sorted_scores.size - 1]))
    cum_tp = np.cumsum(sorted_labels == 1)[distinct_idx]
    cum_fp = np.cumsum(sorted_labels == 0)[distinct_idx]

    tp_all = np.concatenate(([0], cum_tp))
    fp_all = np.concatenate(([0], cum_fp))

    p_miss_spoof = fp_all / n_spoof
    p_fa_real = (n_real - tp_all) / n_real

    w_miss = float(c_miss) * float(p_spoof)
    w_fa = float(c_fa) * (1.0 - float(p_spoof))
    dcf = w_miss * p_miss_spoof + w_fa * p_fa_real
    default_cost = min(w_miss, w_fa)
    return float(np.min(dcf) / default_cost)


def fit_temperature(labels, logits, *, min_temp: float = 0.01, max_temp: float = 100.0) -> float:
    """Fit a single positive temperature ``T`` minimizing binary NLL on dev logits.

    Accepts either 1D genuine-vs-spoof logit differences ``(N,)`` or 2D binary
    class logits ``(N, 2)`` ordered as ``[spoof_logit, real_logit]`` (where
    ``label=1`` is real and ``label=0`` is spoof). Uses pure-NumPy golden-section
    search over ``log(T)`` (strictly unimodal for binary logistic NLL).
    """
    if not (math.isfinite(min_temp) and math.isfinite(max_temp) and 0.0 < min_temp < max_temp):
        raise ValueError("Temperature bounds must satisfy 0 < min_temp < max_temp")

    labels_arr = np.asarray(labels, dtype=np.int64)
    logits_arr = np.asarray(logits, dtype=np.float64)
    if logits_arr.ndim == 2 and logits_arr.shape[1] == 2:
        diff = logits_arr[:, 1] - logits_arr[:, 0]
    elif logits_arr.ndim == 1:
        diff = logits_arr
    else:
        raise ValueError("logits must have shape (N,) or (N, 2)")

    labels_arr, diff = _validate_binary_arrays(labels_arr, diff, require_unit_interval=False)
    if np.all(diff == 0.0):
        return 1.0

    y = labels_arr.astype(np.float64)

    def nll(log_t: float) -> float:
        scaled = diff * math.exp(-log_t)
        return float(np.mean(np.logaddexp(0.0, scaled) - y * scaled))

    low = math.log(min_temp)
    high = math.log(max_temp)
    phi = (math.sqrt(5.0) - 1.0) / 2.0  # ~0.61803398875

    left = high - phi * (high - low)
    right = low + phi * (high - low)
    f_left = nll(left)
    f_right = nll(right)
    for _ in range(80):
        if f_left < f_right:
            high = right
            right = left
            f_right = f_left
            left = high - phi * (high - low)
            f_left = nll(left)
        else:
            low = left
            left = right
            f_left = f_right
            right = low + phi * (high - low)
            f_right = nll(right)

    candidates = [
        (nll(math.log(min_temp)), min_temp),
        (nll(math.log(max_temp)), max_temp),
        (nll(0.5 * (low + high)), math.exp(0.5 * (low + high))),
    ]
    _, best_temp = min(candidates, key=lambda item: item[0])
    return float(best_temp)
