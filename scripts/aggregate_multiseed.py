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


def summarize_values(values: list[float]) -> dict[str, float | int]:
    """Return n, mean, sample std, and 95% confidence interval half-width."""
    n = len(values)
    if n == 0:
        raise ValueError("Cannot summarize an empty list of metric values")
    mean = sum(values) / n
    if n == 1:
        return {"n": 1, "mean": mean, "std": 0.0, "ci95_low": mean, "ci95_high": mean}
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    std = math.sqrt(var)
    t_crit = _T95.get(n - 1, 1.96)
    half = t_crit * std / math.sqrt(n)
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
    }


def aggregate_runs(input_paths: list[Path], section: str = "test") -> dict[str, object]:
    """Aggregate numeric metrics per condition across multiple seed JSON files."""
    if not input_paths:
        raise ValueError("Provide at least one metrics JSON file")
    collected: dict[str, dict[str, list[float]]] = {}
    sources: list[dict[str, str]] = []
    for path in input_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        sources.append({"path": portable_path(path), "sha256": sha256_file(path)})
        block = payload.get(section)
        if not isinstance(block, dict):
            raise ValueError(f"Missing section {section!r} in {path}")
        for condition, metrics in block.items():
            if not isinstance(metrics, dict):
                continue
            bucket = collected.setdefault(condition, {})
            for key, value in metrics.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                    bucket.setdefault(key, []).append(float(value))
    summary = {
        condition: {key: summarize_values(vals) for key, vals in sorted(metrics.items())}
        for condition, metrics in sorted(collected.items())
    }
    return {
        "schema_version": 1,
        "section": section,
        "seed_count": len(input_paths),
        "inputs": sources,
        "conditions": summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--section", default="test")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file")
    result = aggregate_runs(args.inputs, section=args.section)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
