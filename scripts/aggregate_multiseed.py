#!/usr/bin/env python3
"""Aggregate multi-seed evaluation metrics with mean, std, and 95% CI."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from reproducibility import portable_path, sha256_file

# Two-sided 95% Student-t critical values for df = 1..10 (fallback: 1.96).
_T95 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
}

CONSISTENCY_KEYS = ("arm", "manifest_sha256", "config_sha256", "score_mode")

BOUNDED_01_METRICS = frozenset({
    "accuracy",
    "balanced_accuracy",
    "brier_score",
    "dev_accuracy",
    "ece_10bin",
    "eer",
    "f1",
    "false_alarm_on_real",
    "min_dcf_callcenter",
    "min_dcf_symmetric",
    "missed_synthetic",
    "precision",
    "real_false_alarm_rate",
    "recall",
    "roc_auc",
    "speaker_macro_false_alarm",
    "spoof_miss_rate",
    "spoof_recall",
    "train_accuracy",
})


def summarize_values(values: list[float], *, bounded_01: bool = False) -> dict[str, object]:
    """Return n, mean, sample std, min/max, and 95% confidence interval."""
    n = len(values)
    if n == 0:
        raise ValueError("Cannot summarize an empty list of metric values")
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in values):
        raise ValueError("Metric values must be finite numbers")
    floats = [float(x) for x in values]
    mean = sum(floats) / n
    low_val = min(floats)
    high_val = max(floats)
    if n == 1:
        std = 0.0
        ci_low = mean
        ci_high = mean
    else:
        var = sum((x - mean) ** 2 for x in floats) / (n - 1)
        std = math.sqrt(var)
        t_crit = _T95.get(n - 1, 1.96)
        half = t_crit * std / math.sqrt(n)
        ci_low = mean - half
        ci_high = mean + half
    summary: dict[str, object] = {
        "n": n,
        "mean": mean,
        "std": std,
        "min": low_val,
        "max": high_val,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "ci_95": [ci_low, ci_high],
    }
    if bounded_01:
        summary["ci_95_clipped"] = [max(0.0, ci_low), min(1.0, ci_high)]
    return summary


def _validate_consistency(payloads: list[tuple[Path, dict[str, object]]]) -> dict[str, object]:
    consistent: dict[str, object] = {}
    for field in CONSISTENCY_KEYS:
        present = [(path, payload[field]) for path, payload in payloads if payload.get(field) is not None]
        if not present:
            continue
        unique_values = {value for _, value in present}
        if len(unique_values) > 1 or len(present) != len(payloads):
            details = ", ".join(f"{path.name}={payload.get(field)!r}" for path, payload in payloads)
            raise ValueError(
                f"Inconsistent {field} across inputs ({details}); pass --allow-mixed to override"
            )
        consistent[field] = next(iter(unique_values))
    return consistent


def aggregate_runs(
    input_paths: list[Path],
    section: str = "test",
    *,
    allow_mixed: bool = False,
) -> dict[str, object]:
    """Aggregate numeric metrics per condition across multiple seed JSON files."""
    if not input_paths:
        raise ValueError("Provide at least one metrics JSON file")
    collected: dict[str, dict[str, list[float]]] = {}
    sources: list[dict[str, str]] = []
    seen_paths: set[Path] = set()
    seen_seeds: set[int] = set()
    loaded_payloads: list[tuple[Path, dict[str, object]]] = []
    for path in input_paths:
        resolved = path.expanduser().resolve()
        if resolved in seen_paths:
            raise ValueError(f"Duplicate input metrics path: {path}")
        seen_paths.add(resolved)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"Metrics file must contain a JSON object: {path}")
        loaded_payloads.append((path, payload))
        seed_val = payload.get("seed")
        if seed_val is not None:
            if type(seed_val) is bool or not isinstance(seed_val, int):
                raise ValueError(f"Invalid seed {seed_val!r} in {path}")
            if seed_val in seen_seeds:
                raise ValueError(f"Duplicate seed {seed_val!r} in {path}")
            seen_seeds.add(seed_val)
        sources.append({"path": portable_path(path), "sha256": sha256_file(path)})
        block = payload.get(section)
        if not isinstance(block, dict):
            raise ValueError(f"Missing section {section!r} in {path}")
        for condition, metrics in block.items():
            if not isinstance(metrics, dict):
                continue
            bucket = collected.setdefault(condition, {})
            for key, value in metrics.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    if not math.isfinite(value):
                        raise ValueError(f"Non-finite metric {condition}.{key}={value!r} in {path}")
                    bucket.setdefault(key, []).append(float(value))

    metadata: dict[str, object] = {}
    if not allow_mixed:
        metadata = _validate_consistency(loaded_payloads)

    expected_count = len(input_paths)
    for condition, metrics in sorted(collected.items()):
        for key, vals in sorted(metrics.items()):
            if len(vals) != expected_count:
                raise ValueError(
                    f"Metric {condition}.{key} present in {len(vals)}/{expected_count} inputs; "
                    "all seeds must report finite values for every aggregated metric"
                )
    summary = {
        condition: {
            key: summarize_values(vals, bounded_01=(key in BOUNDED_01_METRICS))
            for key, vals in sorted(metrics.items())
        }
        for condition, metrics in sorted(collected.items())
    }
    result: dict[str, object] = {
        "schema_version": 1,
        "section": section,
        "seed_count": len(input_paths),
        "allow_mixed": allow_mixed,
        "inputs": sources,
        "conditions": summary,
    }
    score_modes = [
        payload["score_mode"]
        for _, payload in loaded_payloads
        if payload.get("score_mode") is not None
    ]
    if len(score_modes) == len(loaded_payloads) and len(set(score_modes)) == 1:
        result["score_mode"] = score_modes[0]
    git_values = [
        payload["git"]
        for _, payload in loaded_payloads
        if payload.get("git") is not None
    ]
    if git_values:
        unique_git: list[object] = []
        seen_git: set[str] = set()
        for entry in git_values:
            digest = json.dumps(entry, sort_keys=True)
            if digest not in seen_git:
                seen_git.add(digest)
                unique_git.append(entry)
        git_summary: object = (
            unique_git[0]
            if len(unique_git) == 1 and len(git_values) == len(loaded_payloads)
            else unique_git
        )
        result["git"] = git_summary
        if metadata:
            metadata["git"] = git_summary
    if metadata:
        result["metadata"] = metadata
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--section", default="test")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--allow-mixed",
        action="store_true",
        help="Allow aggregating runs with differing arm, manifest_sha256, config_sha256, or score_mode",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file")
    result = aggregate_runs(args.inputs, section=args.section, allow_mixed=args.allow_mixed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
