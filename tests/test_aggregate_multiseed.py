"""Unit tests for multi-seed metric aggregation with 95% confidence intervals."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from aggregate_multiseed import aggregate_runs, main, summarize_values  # noqa: E402


class AggregateMultiseedTests(unittest.TestCase):
    def test_summarize_values_three_seeds(self) -> None:
        stats = summarize_values([0.20, 0.25, 0.30])
        self.assertEqual(stats["n"], 3)
        self.assertAlmostEqual(stats["mean"], 0.25)
        self.assertAlmostEqual(stats["std"], 0.05)
        self.assertAlmostEqual(stats["min"], 0.20)
        self.assertAlmostEqual(stats["max"], 0.30)
        self.assertLess(stats["ci95_low"], 0.25)
        self.assertGreater(stats["ci95_high"], 0.25)
        self.assertEqual(stats["ci_95"], [stats["ci95_low"], stats["ci95_high"]])
        self.assertNotIn("ci_95_clipped", stats)

    def test_summarize_values_bounded_01_clips_ci_95(self) -> None:
        low_stats = summarize_values([0.01, 0.02, 0.25], bounded_01=True)
        self.assertLess(low_stats["ci95_low"], 0.0)
        self.assertEqual(low_stats["ci_95_clipped"][0], 0.0)
        self.assertAlmostEqual(low_stats["ci_95_clipped"][1], low_stats["ci95_high"])

        high_stats = summarize_values([0.75, 0.98, 0.99], bounded_01=True)
        self.assertGreater(high_stats["ci95_high"], 1.0)
        self.assertAlmostEqual(high_stats["ci_95_clipped"][0], high_stats["ci95_low"])
        self.assertEqual(high_stats["ci_95_clipped"][1], 1.0)

        with self.assertRaises(ValueError):
            summarize_values([0.1, float("nan")])
        with self.assertRaises(ValueError):
            summarize_values([0.1, float("inf")])

    def test_aggregate_runs_groups_by_condition_and_metric(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            paths = []
            for idx, eer in enumerate((0.02, 0.05, 0.25)):
                p = base / f"seed_{idx}.json"
                p.write_text(
                    json.dumps(
                        {
                            "seed": 100 + idx,
                            "arm": "M1",
                            "manifest_sha256": "manifest_abc",
                            "config_sha256": "config_xyz",
                            "test": {
                                "clean": {"eer": eer, "roc_auc": 0.95, "records": 100},
                                "opus": {"eer": eer + 0.05},
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                paths.append(p)
            result = aggregate_runs(paths)
            self.assertEqual(result["seed_count"], 3)
            self.assertAlmostEqual(result["conditions"]["clean"]["eer"]["mean"], (0.02 + 0.05 + 0.25) / 3)
            self.assertEqual(result["conditions"]["clean"]["eer"]["min"], 0.02)
            self.assertEqual(result["conditions"]["clean"]["eer"]["max"], 0.25)
            self.assertEqual(result["conditions"]["clean"]["eer"]["ci_95_clipped"][0], 0.0)
            self.assertNotIn("ci_95_clipped", result["conditions"]["clean"]["records"])
            self.assertEqual(result["metadata"]["arm"], "M1")
            self.assertEqual(len(result["inputs"]), 3)
            self.assertFalse(any(item["path"].startswith("/") for item in result["inputs"]))

    def test_duplicate_path_and_duplicate_seed_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            p1 = base / "s1.json"
            p2 = base / "s2.json"
            payload = {"seed": 2209, "test": {"clean": {"eer": 0.1}}}
            p1.write_text(json.dumps(payload), encoding="utf-8")
            p2.write_text(json.dumps(payload), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Duplicate input"):
                aggregate_runs([p1, p1])
            with self.assertRaisesRegex(ValueError, "Duplicate seed"):
                aggregate_runs([p1, p2])

    def test_nan_and_inf_metrics_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            p_ok = base / "ok.json"
            p_nan = base / "nan.json"
            p_inf = base / "inf.json"
            p_ok.write_text('{"seed": 1, "test": {"clean": {"eer": 0.1}}}', encoding="utf-8")
            p_nan.write_text('{"seed": 2, "test": {"clean": {"eer": NaN}}}', encoding="utf-8")
            p_inf.write_text('{"seed": 3, "test": {"clean": {"eer": Infinity}}}', encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Non-finite"):
                aggregate_runs([p_ok, p_nan])
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                aggregate_runs([p_ok, p_inf])

    def test_cross_seed_consistency_and_allow_mixed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            p1 = base / "s1.json"
            p2 = base / "s2.json"
            base_payload = {
                "seed": 1,
                "arm": "M1",
                "manifest_sha256": "m_aaa",
                "config_sha256": "c_aaa",
                "test": {"clean": {"eer": 0.10}},
            }
            p1.write_text(json.dumps(base_payload), encoding="utf-8")

            for field, bad_value in (
                ("arm", "M2"),
                ("manifest_sha256", "m_bbb"),
                ("config_sha256", "c_bbb"),
            ):
                p2.write_text(json.dumps({**base_payload, "seed": 2, field: bad_value}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, f"Inconsistent {field}"):
                    aggregate_runs([p1, p2])
                mixed = aggregate_runs([p1, p2], allow_mixed=True)
                self.assertTrue(mixed["allow_mixed"])
                self.assertEqual(mixed["seed_count"], 2)

            # CLI --allow-mixed flag works end-to-end
            out_path = base / "agg.json"
            argv = [
                "aggregate_multiseed",
                "--inputs", str(p1), str(p2),
                "--allow-mixed",
                "--output", str(out_path),
            ]
            with patch.object(sys, "argv", argv):
                self.assertEqual(main(), 0)
            written = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(written["allow_mixed"])


if __name__ == "__main__":
    unittest.main()
