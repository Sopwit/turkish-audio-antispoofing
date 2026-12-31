"""Unit tests for multi-seed metric aggregation with 95% confidence intervals."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from aggregate_multiseed import aggregate_runs, summarize_values  # noqa: E402


class AggregateMultiseedTests(unittest.TestCase):
    def test_summarize_values_three_seeds(self) -> None:
        stats = summarize_values([0.20, 0.25, 0.30])
        self.assertEqual(stats["n"], 3)
        self.assertAlmostEqual(stats["mean"], 0.25)
        self.assertAlmostEqual(stats["std"], 0.05)
        self.assertLess(stats["ci95_low"], 0.25)
        self.assertGreater(stats["ci95_high"], 0.25)

    def test_aggregate_runs_groups_by_condition_and_metric(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            paths = []
            for idx, eer in enumerate((0.20, 0.24, 0.28)):
                p = base / f"seed_{idx}.json"
                p.write_text(
                    json.dumps(
                        {
                            "test": {
                                "clean": {"eer": eer, "roc_auc": 0.85},
                                "opus": {"eer": eer + 0.05},
                            }
                        }
                    ),
                    encoding="utf-8",
                )
                paths.append(p)
            result = aggregate_runs(paths)
            self.assertEqual(result["seed_count"], 3)
            self.assertAlmostEqual(result["conditions"]["clean"]["eer"]["mean"], 0.24)
            self.assertAlmostEqual(result["conditions"]["opus"]["eer"]["mean"], 0.29)
            self.assertEqual(len(result["inputs"]), 3)
            self.assertFalse(any(item["path"].startswith("/") for item in result["inputs"]))


if __name__ == "__main__":
    unittest.main()
