"""Statistical significance tests and stratified cluster bootstrap utilities.

All heavy numerical dependencies (NumPy/SciPy) are imported lazily so this module
can be imported cleanly under bare Python without scientific packages installed.
"""

from __future__ import annotations

import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence


def _exact_two_sided_binomial_p(k: int, n: int) -> float:
    """Return the exact two-sided binomial p-value for Bin(n, 0.5) at tail k."""
    if n <= 0:
        return 1.0
    tail = min(k, n - k)
    if tail * 2 == n:
        return 1.0
    if n <= 1000:
        total = sum(math.comb(n, i) for i in range(tail + 1))
        return float(min(1.0, (2 * total) / (1 << n)))
    if n <= 2000:
        total = sum(math.comb(n, i) for i in range(tail + 1))
        log_p = math.log(total) + (1 - n) * math.log(2.0)
        return float(min(1.0, math.exp(log_p)))
    try:
        from scipy.stats import binomtest

        return float(binomtest(tail, n, p=0.5, alternative="two-sided").pvalue)
    except ImportError:
        log2 = math.log(2.0)
        lgamma_n1 = math.lgamma(n + 1)
        log_terms = [
            lgamma_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * log2
            for i in range(tail + 1)
        ]
        max_log = max(log_terms)
        log_sum = max_log + math.log(sum(math.exp(val - max_log) for val in log_terms))
        return float(min(1.0, 2.0 * math.exp(log_sum)))


def mcnemar_exact(
    y_true: Sequence[Any],
    pred_a: Sequence[Any],
    pred_b: Sequence[Any],
) -> dict[str, int | float]:
    """Run the two-sided exact binomial McNemar test on paired predictions.

    Discordant pair counts:
        - ``b``: model A is correct and model B is wrong.
        - ``c``: model A is wrong and model B is correct.

    Returns:
        Dictionary with keys ``"b"``, ``"c"``, ``"n_discordant"``, and ``"p_value"``.
    """
    y_list = list(y_true)
    a_list = list(pred_a)
    b_list = list(pred_b)
    if not y_list:
        raise ValueError("mcnemar_exact requires non-empty input sequences")
    if not (len(y_list) == len(a_list) == len(b_list)):
        raise ValueError("y_true, pred_a, and pred_b must have the same length")

    b_count = 0
    c_count = 0
    for truth, pa, pb in zip(y_list, a_list, b_list):
        a_correct = bool(pa == truth)
        b_correct = bool(pb == truth)
        if a_correct and not b_correct:
            b_count += 1
        elif b_correct and not a_correct:
            c_count += 1

    n_discordant = b_count + c_count
    p_value = _exact_two_sided_binomial_p(min(b_count, c_count), n_discordant)
    return {
        "b": int(b_count),
        "c": int(c_count),
        "n_discordant": int(n_discordant),
        "p_value": float(p_value),
    }


def _compute_midrank(values):
    """Compute 1-based mid-ranks for a 1D NumPy array in O(N log N)."""
    import numpy as np

    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    n = sorted_vals.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        val = sorted_vals[i]
        while j < n and sorted_vals[j] == val:
            j += 1
        ranks[i:j] = 0.5 * (i + j + 1)
        i = j
    out = np.empty(n, dtype=np.float64)
    out[order] = ranks
    return out


def _fast_delong_components(pos_scores, neg_scores):
    """Return (auc, v01, v10) via Sun & Xu (2014) mid-rank DeLong decomposition."""
    import numpy as np

    m = pos_scores.size
    n = neg_scores.size
    tx = _compute_midrank(pos_scores)
    ty = _compute_midrank(neg_scores)
    tz = _compute_midrank(np.concatenate([pos_scores, neg_scores]))
    v01 = (tz[:m] - tx) / float(n)
    v10 = 1.0 - (tz[m:] - ty) / float(m)
    auc = float(np.mean(v01))
    return auc, v01, v10


def _validate_binary_score_inputs(y_true, *score_arrays):
    import numpy as np

    y_arr = np.asarray(y_true, dtype=np.int64)
    if y_arr.ndim != 1 or y_arr.size == 0:
        raise ValueError("y_true must be a non-empty 1D binary sequence")
    if not np.all(np.isin(y_arr, (0, 1))):
        raise ValueError("y_true must contain only binary labels 0 and 1")

    validated = []
    for scores in score_arrays:
        s_arr = np.asarray(scores, dtype=np.float64)
        if s_arr.ndim != 1 or s_arr.shape != y_arr.shape:
            raise ValueError("Score arrays must be 1D and match the length of y_true")
        if not np.all(np.isfinite(s_arr)):
            raise ValueError("Scores must be finite")
        validated.append(s_arr)
    return y_arr, validated


def delong_roc_auc_test(
    y_true: Sequence[int],
    scores_a: Sequence[float],
    scores_b: Sequence[float],
) -> dict[str, float]:
    """Run the fast Sun & Xu (2014) mid-rank DeLong test for two correlated ROC-AUCs.

    Convention:
        ``delta_auc = auc_a - auc_b`` (positive when ``scores_a`` outperforms ``scores_b``).

    Returns:
        Dictionary with keys ``"auc_a"``, ``"auc_b"``, ``"delta_auc"``, ``"z_stat"``,
        and ``"p_value"``.
    """
    import numpy as np

    y_arr, (sa, sb) = _validate_binary_score_inputs(y_true, scores_a, scores_b)
    pos_mask = y_arr == 1
    neg_mask = y_arr == 0
    m = int(np.sum(pos_mask))
    n = int(np.sum(neg_mask))
    if m < 2 or n < 2:
        raise ValueError("delong_roc_auc_test requires at least 2 positive and 2 negative samples")

    auc_a, v01_a, v10_a = _fast_delong_components(sa[pos_mask], sa[neg_mask])
    auc_b, v01_b, v10_b = _fast_delong_components(sb[pos_mask], sb[neg_mask])

    v01 = np.vstack([v01_a, v01_b])
    v10 = np.vstack([v10_a, v10_b])
    s01 = np.cov(v01, ddof=1)
    s10 = np.cov(v10, ddof=1)
    cov = s01 / float(m) + s10 / float(n)

    delta_auc = float(auc_a - auc_b)
    variance = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if variance <= 1e-18:
        if abs(delta_auc) <= 1e-15:
            z_stat = 0.0
            p_value = 1.0
        else:
            z_stat = math.copysign(math.inf, delta_auc)
            p_value = 0.0
    else:
        z_stat = float(delta_auc / math.sqrt(variance))
        p_value = float(math.erfc(abs(z_stat) / math.sqrt(2.0)))

    return {
        "auc_a": float(auc_a),
        "auc_b": float(auc_b),
        "delta_auc": delta_auc,
        "z_stat": z_stat,
        "p_value": p_value,
    }


def _build_stratified_clusters(y_arr, clusters: Sequence[Any]):
    """Group sample indices into deterministic class-stratified cluster strata.

    Pure negative clusters (e.g. spoof generators), pure positive clusters
    (e.g. real speakers), and mixed clusters (paired real+spoof speakers) are
    each resampled independently with replacement so every bootstrap replicate
    preserves cluster integrity and retains both binary classes.
    """
    import numpy as np

    if len(clusters) != y_arr.size:
        raise ValueError("clusters must have the same length as y_true")

    by_cluster: dict[Any, list[int]] = defaultdict(list)
    for idx, cluster_id in enumerate(clusters):
        if cluster_id is None:
            raise ValueError("clusters must not contain None values")
        by_cluster[cluster_id].append(idx)

    pos_only: list[Any] = []
    neg_only: list[Any] = []
    mixed: list[Any] = []
    for key in sorted(by_cluster.keys(), key=lambda item: (type(item).__qualname__, str(item))):
        indices = np.asarray(by_cluster[key], dtype=np.int64)
        labels = y_arr[indices]
        has_pos = bool(np.any(labels == 1))
        has_neg = bool(np.any(labels == 0))
        if has_pos and has_neg:
            mixed.append(indices)
        elif has_pos:
            pos_only.append(indices)
        else:
            neg_only.append(indices)

    strata = [stratum for stratum in (neg_only, pos_only, mixed) if stratum]
    total_clusters = len(pos_only) + len(neg_only) + len(mixed)
    return strata, total_clusters


def _validate_bootstrap_params(n_boot: int, alpha: float) -> None:
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 1:
        raise ValueError("n_boot must be a positive integer")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly between 0 and 1")


def _sample_stratum_indices(rng, strata):
    import numpy as np

    parts = []
    for stratum in strata:
        k = len(stratum)
        picks = rng.integers(0, k, size=k)
        for pick in picks:
            parts.append(stratum[int(pick)])
    return np.concatenate(parts)


def cluster_bootstrap_ci(
    y_true: Sequence[int],
    scores: Sequence[float],
    clusters: Sequence[Any],
    metric_fn: Callable[[Any, Any], float],
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 2209,
) -> dict[str, int | float]:
    """Compute a stratified speaker-/generator-cluster bootstrap confidence interval.

    Returns:
        Dictionary with keys ``"estimate"``, ``"ci_low"``, ``"ci_high"``,
        ``"n_boot"``, and ``"n_clusters"``.
    """
    import numpy as np

    _validate_bootstrap_params(n_boot, alpha)
    y_arr, (s_arr,) = _validate_binary_score_inputs(y_true, scores)
    strata, n_clusters = _build_stratified_clusters(y_arr, clusters)

    estimate = float(metric_fn(y_arr, s_arr))
    if not math.isfinite(estimate):
        raise ValueError("metric_fn returned a non-finite point estimate")

    rng = np.random.default_rng(seed)
    boot_values = np.empty(n_boot, dtype=np.float64)
    for idx in range(n_boot):
        sample_idx = _sample_stratum_indices(rng, strata)
        val = float(metric_fn(y_arr[sample_idx], s_arr[sample_idx]))
        if not math.isfinite(val):
            raise ValueError("metric_fn returned a non-finite value during bootstrap")
        boot_values[idx] = val

    ci_low = float(np.quantile(boot_values, alpha / 2.0))
    ci_high = float(np.quantile(boot_values, 1.0 - alpha / 2.0))
    return {
        "estimate": estimate,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_boot": int(n_boot),
        "n_clusters": int(n_clusters),
    }


def paired_cluster_bootstrap_delta(
    y_true: Sequence[int],
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    clusters: Sequence[Any],
    metric_fn: Callable[[Any, Any], float],
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 2209,
) -> dict[str, int | float]:
    """Compute a paired cluster-bootstrap CI and two-sided p-value for ``metric(a) - metric(b)``.

    Returns:
        Dictionary with keys ``"estimate_a"``, ``"estimate_b"``, ``"delta"``,
        ``"ci_low"``, ``"ci_high"``, ``"p_value"``, ``"n_boot"``, and ``"n_clusters"``.
    """
    import numpy as np

    _validate_bootstrap_params(n_boot, alpha)
    y_arr, (sa_arr, sb_arr) = _validate_binary_score_inputs(y_true, scores_a, scores_b)
    strata, n_clusters = _build_stratified_clusters(y_arr, clusters)

    estimate_a = float(metric_fn(y_arr, sa_arr))
    estimate_b = float(metric_fn(y_arr, sb_arr))
    if not (math.isfinite(estimate_a) and math.isfinite(estimate_b)):
        raise ValueError("metric_fn returned a non-finite point estimate")
    delta = float(estimate_a - estimate_b)

    rng = np.random.default_rng(seed)
    boot_deltas = np.empty(n_boot, dtype=np.float64)
    for idx in range(n_boot):
        sample_idx = _sample_stratum_indices(rng, strata)
        val_a = float(metric_fn(y_arr[sample_idx], sa_arr[sample_idx]))
        val_b = float(metric_fn(y_arr[sample_idx], sb_arr[sample_idx]))
        if not (math.isfinite(val_a) and math.isfinite(val_b)):
            raise ValueError("metric_fn returned a non-finite value during bootstrap")
        boot_deltas[idx] = val_a - val_b

    ci_low = float(np.quantile(boot_deltas, alpha / 2.0))
    ci_high = float(np.quantile(boot_deltas, 1.0 - alpha / 2.0))
    if np.all(boot_deltas == 0.0):
        p_value = 1.0
    else:
        p_le = (1.0 + float(np.sum(boot_deltas <= 0.0))) / float(n_boot + 1)
        p_ge = (1.0 + float(np.sum(boot_deltas >= 0.0))) / float(n_boot + 1)
        p_value = float(min(1.0, 2.0 * min(p_le, p_ge)))

    return {
        "estimate_a": estimate_a,
        "estimate_b": estimate_b,
        "delta": delta,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_value,
        "n_boot": int(n_boot),
        "n_clusters": int(n_clusters),
    }


def load_scores_archive(
    path: str | Path,
    *,
    channel: str | None = None,
) -> dict[str, list[Any]]:
    """Load a ``.scores.jsonl.gz`` or ``.jsonl`` archive into aligned lists and rows.

    Every loaded row receives a safe non-null ``"cluster"`` key using the
    fallback ``speaker_id -> generator -> family -> "unknown"`` so synthetic
    rows with ``speaker_id=None`` never fail in :func:`cluster_bootstrap_ci` or
    :func:`paired_cluster_bootstrap_delta`.
    """
    archive_path = Path(path)
    if not archive_path.is_file():
        raise FileNotFoundError(f"Scores archive not found: {archive_path}")

    is_gzip = archive_path.suffix == ".gz"
    if not is_gzip:
        with archive_path.open("rb") as probe:
            is_gzip = probe.read(2) == b"\x1f\x8b"

    opener = gzip.open if is_gzip else open
    rows: list[dict[str, Any]] = []
    clip_ids: list[Any] = []
    channels: list[Any] = []
    y_true: list[int] = []
    scores: list[float] = []
    clusters: list[str] = []

    with opener(archive_path, "rt", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object on line {line_no} of {archive_path}")
            if channel is not None and row.get("channel") != channel:
                continue

            label = row.get("label")
            if isinstance(label, bool) or not isinstance(label, int) or label not in (0, 1):
                raise ValueError(f"Invalid binary label on line {line_no} of {archive_path}: {label!r}")

            score_val = row.get("score")
            if (
                isinstance(score_val, bool)
                or not isinstance(score_val, (int, float))
                or not math.isfinite(score_val)
            ):
                raise ValueError(
                    f"Invalid finite score on line {line_no} of {archive_path}: {score_val!r}"
                )

            cluster = str(row.get("speaker_id") or row.get("generator") or row.get("family") or "unknown")
            enriched = {**row, "cluster": cluster}
            rows.append(enriched)
            clip_ids.append(row.get("clip_id"))
            channels.append(row.get("channel"))
            y_true.append(int(label))
            scores.append(float(score_val))
            clusters.append(cluster)

    return {
        "rows": rows,
        "clip_ids": clip_ids,
        "channels": channels,
        "y_true": y_true,
        "scores": scores,
        "clusters": clusters,
    }
