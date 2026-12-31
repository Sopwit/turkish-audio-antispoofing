#!/usr/bin/env python3
"""Reproducible metadata shortcut audit for single-manifest protocols (v2/v3/v4/v5)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from audit_metadata_shortcut import describe, evaluate, samples
from reproducibility import portable_path, sha256_file


def audit_manifest(
    manifest_path: Path,
    *,
    train_split: str = "train",
    dev_split: str = "dev",
    test_split: str = "test",
    protocol: str = "metadata-shortcut-v3-clean-check",
) -> dict[str, object]:
    """Evaluate metadata shortcut baselines from ``train_split`` to dev/test."""
    train = samples(manifest_path, {train_split})
    if not train[0]:
        raise ValueError(f"No rows found for train split {train_split!r}")

    tests: dict[str, tuple[list[dict], list[dict]]] = {}
    for label, split_name in (("dev_clean", dev_split), ("test_clean", test_split)):
        cohort = samples(manifest_path, {split_name})
        if cohort[0]:
            tests[label] = cohort
    if not tests:
        raise ValueError("No evaluation rows found for dev or test splits")

    balanced_accuracy = evaluate(train, tests)
    max_source_only = max(item["source_only"] for item in balanced_accuracy.values())
    max_format_only = max(item["format_only"] for item in balanced_accuracy.values())
    shortcut_warning = max_source_only > 0.65 or max_format_only > 0.60
    sci_01_status = "OPEN" if shortcut_warning else "METADATA_SHORTCUTS_OK"

    if shortcut_warning:
        reasons = []
        if max_source_only > 0.65:
            reasons.append(f"source_only={max_source_only:g} > 0.65")
        if max_format_only > 0.60:
            reasons.append(f"format_only={max_format_only:g} > 0.60")
        warning_note = (
            f"KISAYOL UYARISI: {', '.join(reasons)}. "
            "Mevcut yerel veri setleri paired (ayni kaynak/cumle/oturum) olmadigi icin "
            "metadata alani gercek/sentetik sinifini ayirmaya devam etmektedir. SCI-01 acik kalir."
        )
    else:
        warning_note = (
            f"Metadata kisayol esikleri asilmadi (max source_only={max_source_only:g}, "
            f"max format_only={max_format_only:g})."
        )

    conditions = {"train": train, **tests}
    return {
        "protocol": protocol,
        "scope": "train->dev and train->test (clean 16 kHz mono PCM_16 RMS-normalized)",
        "manifest": portable_path(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "train_count": len(train[0]),
        "eval_counts": {name: len(rows) for name, (rows, _) in tests.items()},
        "balanced_accuracy": balanced_accuracy,
        "shortcut_warning": shortcut_warning,
        "sci_01_status": sci_01_status,
        "warning_note": warning_note,
        "metadata_by_condition": {
            name: describe(rows, features) for name, (rows, features) in conditions.items()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--dev-split", default="dev")
    parser.add_argument("--test-split", default="test")
    parser.add_argument("--protocol", default="metadata-shortcut-v3-clean-check")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file")
    result = audit_manifest(
        args.manifest,
        train_split=args.train_split,
        dev_split=args.dev_split,
        test_split=args.test_split,
        protocol=args.protocol,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
