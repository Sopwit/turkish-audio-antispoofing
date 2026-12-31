"""Unit tests for classification, calibration, minDCF, and temperature scaling metrics."""

from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

HAS_METRICS_DEPS = all(importlib.util.find_spec(name) for name in ("numpy", "sklearn"))


@unittest.skipUnless(HAS_METRICS_DEPS, "requires numpy and scikit-learn")
class MetricsTests(unittest.TestCase):
    def test_equal_error_rate_extremes_and_crossing(self) -> None:
        import numpy as np
        from metrics import equal_error_rate

        labels = np.array([0, 0, 0, 1, 1, 1])
        self.assertAlmostEqual(equal_error_rate(labels, np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])), 0.0)
        self.assertAlmostEqual(equal_error_rate(labels, np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])), 1.0)
        # Symmetric overlap: 1 of 3 misordered on each side
        eer = equal_error_rate(labels, np.array([0.1, 0.2, 0.8, 0.2, 0.7, 0.9]))
        self.assertGreater(eer, 0.0)
        self.assertLess(eer, 0.5)

    def test_classification_metrics_backward_compatible_and_conventions(self) -> None:
        from metrics import classification_metrics

        labels = [0, 0, 0, 0, 1, 1, 1, 1]
        scores = [0.1, 0.2, 0.3, 0.8, 0.2, 0.7, 0.8, 0.9]
        result = classification_metrics(labels, scores, threshold=0.5)

        expected_keys = {
            "positive_class",
            "roc_auc",
            "eer",
            "f1",
            "precision",
            "recall",
            "spoof_recall",
            "spoof_miss_rate",
            "real_false_alarm_rate",
            "balanced_accuracy",
            "confusion_matrix",
        }
        self.assertEqual(set(result.keys()), expected_keys)
        self.assertEqual(result["positive_class"], "real (label=1)")
        # tn=3, fp=1, fn=1, tp=3
        self.assertEqual(result["confusion_matrix"], [[3, 1], [1, 3]])
        self.assertAlmostEqual(result["spoof_recall"], 0.75)
        self.assertAlmostEqual(result["spoof_miss_rate"], 0.25)
        self.assertAlmostEqual(result["real_false_alarm_rate"], 0.25)
        self.assertAlmostEqual(result["recall"], 0.75)
        self.assertAlmostEqual(result["precision"], 0.75)
        self.assertAlmostEqual(result["balanced_accuracy"], 0.75)

        with self.assertRaises(ValueError):
            classification_metrics([1, 1, 1], [0.8, 0.9, 0.7])

    def test_brier_score(self) -> None:
        from metrics import brier_score

        self.assertAlmostEqual(brier_score([0, 0, 1, 1], [0.0, 0.0, 1.0, 1.0]), 0.0)
        self.assertAlmostEqual(brier_score([0, 1], [0.5, 0.5]), 0.25)
        self.assertAlmostEqual(brier_score([0, 1], [0.2, 0.7]), (0.04 + 0.09) / 2.0)

        with self.assertRaises(ValueError):
            brier_score([0, 1], [-0.1, 0.5])
        with self.assertRaises(ValueError):
            brier_score([0, 1], [0.2, 1.1])
        with self.assertRaises(ValueError):
            brier_score([0, 1], [0.2, float("nan")])

    def test_expected_calibration_error(self) -> None:
        from metrics import expected_calibration_error

        # Perfectly calibrated including boundary values 0.0 and 1.0
        self.assertAlmostEqual(expected_calibration_error([0, 0, 1, 1], [0.0, 0.0, 1.0, 1.0], n_bins=10), 0.0)
        self.assertAlmostEqual(expected_calibration_error([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5], n_bins=10), 0.0)

        # Bin (0.8, 0.9]: 2 items with prob 0.85, accuracy 0.5 -> |0.5 - 0.85| = 0.35
        # Bin [0.0, 0.1]: 2 items with prob 0.05, accuracy 0.0 -> |0.0 - 0.05| = 0.05
        # Weighted average: 0.5 * 0.35 + 0.5 * 0.05 = 0.20
        ece = expected_calibration_error([0, 1, 0, 0], [0.85, 0.85, 0.05, 0.05], n_bins=10)
        self.assertAlmostEqual(ece, 0.20)

        with self.assertRaises(ValueError):
            expected_calibration_error([0, 1], [0.2, 0.8], n_bins=0)
        with self.assertRaises(ValueError):
            expected_calibration_error([0, 1], [0.2, 1.2], n_bins=10)

    def test_min_dcf_symmetric_and_callcenter_and_monotone_invariance(self) -> None:
        import numpy as np
        from metrics import min_dcf

        labels = [0, 0, 1, 1]
        # Perfect separation (both probs and unbounded LLRs)
        self.assertAlmostEqual(min_dcf(labels, [0.1, 0.2, 0.8, 0.9]), 0.0)
        self.assertAlmostEqual(min_dcf(labels, [-3.0, -1.0, 2.0, 5.0]), 0.0)

        # Constant scores cannot beat trivial operating point -> 1.0
        self.assertAlmostEqual(min_dcf(labels, [0.5, 0.5, 0.5, 0.5]), 1.0)
        self.assertAlmostEqual(min_dcf(labels, [0.0, 0.0, 0.0, 0.0], p_spoof=0.5, c_miss=1.0, c_fa=1.0), 1.0)

        # Hand-verified case: labels=[0, 0, 1, 1], scores=[0.2, 0.7, 0.4, 0.9]
        # Thresholds yield (P_miss_spoof, P_fa_real):
        #   tau > 0.9: (0.0, 1.0)
        #   tau = 0.9: (0.0, 0.5)
        #   tau = 0.7: (0.5, 0.5)
        #   tau = 0.4: (0.5, 0.0)
        #   tau = 0.2: (1.0, 0.0)
        # Symmetric (p_spoof=0.5, c_miss=1, c_fa=1): default=0.5, min DCF=0.25 -> normalized=0.5
        self.assertAlmostEqual(
            min_dcf(labels, [0.2, 0.7, 0.4, 0.9], p_spoof=0.5, c_miss=1.0, c_fa=1.0),
            0.5,
        )
        # Callcenter (p_spoof=0.05, c_miss=10.0, c_fa=1.0): w_miss=0.5, w_fa=0.95, default=0.5
        #   at (0.5, 0.0): DCF = 0.5 * 0.5 = 0.25 -> normalized = 0.5
        #   at (0.0, 0.5): DCF = 0.95 * 0.5 = 0.475 -> normalized = 0.95
        self.assertAlmostEqual(
            min_dcf(labels, [0.2, 0.7, 0.4, 0.9], p_spoof=0.05, c_miss=10.0, c_fa=1.0),
            0.5,
        )

        # Strictly increasing transform (LLR -> sigmoid(LLR)) leaves min_dcf invariant
        llrs = np.array([-2.2, 0.8, -0.4, 1.7, -0.1, 0.3])
        probs = 1.0 / (1.0 + np.exp(-llrs))
        y = [0, 0, 1, 1, 0, 1]
        self.assertAlmostEqual(min_dcf(y, llrs), min_dcf(y, probs))

        with self.assertRaises(ValueError):
            min_dcf([1, 1], [0.6, 0.9])
        with self.assertRaises(ValueError):
            min_dcf(labels, [0.1, 0.2, 0.8, 0.9], p_spoof=1.0)

    def test_fit_temperature_improves_nll_and_supports_1d_and_2d_logits(self) -> None:
        import numpy as np
        from metrics import fit_temperature

        def binary_nll(y: np.ndarray, z: np.ndarray, temp: float) -> float:
            scaled = z / temp
            return float(np.mean(np.logaddexp(0.0, scaled) - y * scaled))

        rng = np.random.default_rng(2209)
        true_z = rng.normal(0.0, 1.5, size=2000)
        true_p = 1.0 / (1.0 + np.exp(-true_z))
        labels = (rng.random(size=2000) < true_p).astype(np.int64)

        # Overconfident logits (scale 3.5x) -> fitted T should be > 1 and close to 3.5
        overconfident = 3.5 * true_z
        temp_over = fit_temperature(labels, overconfident)
        self.assertGreater(temp_over, 2.5)
        self.assertLess(temp_over, 4.8)
        self.assertLess(binary_nll(labels, overconfident, temp_over), binary_nll(labels, overconfident, 1.0))

        # Underconfident logits (scale 0.3x) -> fitted T should be < 1 and close to 0.3
        underconfident = 0.3 * true_z
        temp_under = fit_temperature(labels, underconfident)
        self.assertGreater(temp_under, 0.15)
        self.assertLess(temp_under, 0.5)
        self.assertLess(binary_nll(labels, underconfident, temp_under), binary_nll(labels, underconfident, 1.0))

        # 2D [spoof_logit, real_logit] matches 1D (real_logit - spoof_logit)
        offset = rng.normal(0.0, 1.0, size=2000)
        logits_2d = np.column_stack([offset, offset + overconfident])
        temp_2d = fit_temperature(labels, logits_2d)
        self.assertAlmostEqual(temp_2d, temp_over, places=6)

        # All-zero logits returns neutral T=1.0
        self.assertEqual(fit_temperature([0, 1, 0, 1], [0.0, 0.0, 0.0, 0.0]), 1.0)

        with self.assertRaises(ValueError):
            fit_temperature([0, 1], np.zeros((2, 3)))
        with self.assertRaises(ValueError):
            fit_temperature([0, 1], [math.nan, 1.0])


if __name__ == "__main__":
    unittest.main()
