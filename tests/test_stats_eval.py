"""Unit tests for Sprint 4: stats_eval, compare_runs, streaming_audio additions, and predict."""

from __future__ import annotations

import contextlib
import csv
import gzip
import importlib.util
import io
import json
import math
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import compare_runs  # noqa: E402
import predict  # noqa: E402
import stats_eval  # noqa: E402
from reproducibility import sha256_file  # noqa: E402
from streaming_audio import (  # noqa: E402
    AudioWindow,
    HOP_SAMPLES,
    RemoteAudioWindows,
    TorchWindowScorer,
    WINDOW_SAMPLES,
)

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_SCIPY = importlib.util.find_spec("scipy") is not None
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_SOUNDFILE = importlib.util.find_spec("soundfile") is not None
HAS_PREDICT_DEPS = HAS_TORCH and HAS_NUMPY and HAS_SOUNDFILE and HAS_SCIPY


def _pcm(sample: int, count: int) -> bytes:
    return struct.pack("<h", sample) * count


def _sample_eval_payload(
    *,
    eer: float = 0.08,
    roc_auc: float = 0.96,
    bacc: float = 0.91,
    score_mode: str = "softmax",
    manifest_sha: str = "a" * 64,
    ckpt_sha: str = "b" * 64,
    commit: str = "1234567890abcdef",
) -> dict:
    return {
        "version": "genuine-softmax-threshold-v1" if score_mode == "softmax" else "genuine-llr-threshold-v1",
        "score_mode": score_mode,
        "seed": 42,
        "arm": "M1",
        "git": {"commit": commit, "dirty": False},
        "manifest_sha256": manifest_sha,
        "checkpoint_sha256": ckpt_sha,
        "config_sha256": "c" * 64,
        "threshold": 0.5,
        "test": {
            "clean": {
                "records": 200,
                "eer": eer,
                "roc_auc": roc_auc,
                "balanced_accuracy": bacc,
                "false_alarm_on_real": 0.07,
                "missed_synthetic": 0.11,
                "speaker_macro_false_alarm": 0.06,
                "min_dcf_symmetric": 0.16,
                "min_dcf_callcenter": 0.28,
                "brier_score": 0.05,
                "ece_10bin": 0.03,
            },
            "g711_mulaw": {
                "records": 200,
                "eer": eer + 0.04,
                "roc_auc": roc_auc - 0.03,
                "balanced_accuracy": bacc - 0.04,
                "false_alarm_on_real": 0.10,
                "missed_synthetic": 0.16,
                "speaker_macro_false_alarm": 0.09,
                "min_dcf_symmetric": 0.24,
                "min_dcf_callcenter": 0.39,
                "brier_score": 0.09,
                "ece_10bin": 0.06,
            },
        },
        "external_real": {
            "fleurs_tr.jsonl": {
                "records": 100,
                "manifest_sha256": "d" * 64,
                "false_alarm_on_real": 0.05,
                "speaker_macro_false_alarm": 0.04,
            }
        },
    }


class McNemarExactTests(unittest.TestCase):
    def test_zero_discordant_pairs_returns_p_one(self) -> None:
        y = [0, 1, 0, 1, 1, 0]
        pred = [0, 1, 1, 1, 0, 0]
        res = stats_eval.mcnemar_exact(y, pred, pred)
        self.assertEqual(res["b"], 0)
        self.assertEqual(res["c"], 0)
        self.assertEqual(res["n_discordant"], 0)
        self.assertEqual(res["p_value"], 1.0)

    def test_known_binomial_exact_values(self) -> None:
        # b = 10, c = 0 => two-sided exact p = 2 / 2^10 = 2 / 1024
        y = [1] * 12
        pred_a = [1] * 12
        pred_b = [0] * 10 + [1] * 2
        res = stats_eval.mcnemar_exact(y, pred_a, pred_b)
        self.assertEqual(res["b"], 10)
        self.assertEqual(res["c"], 0)
        self.assertEqual(res["n_discordant"], 10)
        self.assertAlmostEqual(res["p_value"], 2.0 / 1024.0, places=12)

        # Symmetry: b = 0, c = 10
        res_rev = stats_eval.mcnemar_exact(y, pred_b, pred_a)
        self.assertEqual(res_rev["b"], 0)
        self.assertEqual(res_rev["c"], 10)
        self.assertAlmostEqual(res_rev["p_value"], 2.0 / 1024.0, places=12)

        # Balanced discordant: b = 5, c = 5 => p = 1.0
        pred_a_bal = [1] * 5 + [0] * 5
        pred_b_bal = [0] * 5 + [1] * 5
        res_bal = stats_eval.mcnemar_exact([1] * 10, pred_a_bal, pred_b_bal)
        self.assertEqual(res_bal["b"], 5)
        self.assertEqual(res_bal["c"], 5)
        self.assertEqual(res_bal["p_value"], 1.0)

        # b = 8, c = 2 => 2 * (C(10,0)+C(10,1)+C(10,2)) / 1024 = 112 / 1024
        pred_a_82 = [1] * 8 + [0] * 2
        pred_b_82 = [0] * 8 + [1] * 2
        res_82 = stats_eval.mcnemar_exact([1] * 10, pred_a_82, pred_b_82)
        self.assertAlmostEqual(res_82["p_value"], 112.0 / 1024.0, places=12)

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            stats_eval.mcnemar_exact([], [], [])
        with self.assertRaises(ValueError):
            stats_eval.mcnemar_exact([0, 1], [0], [0, 1])


@unittest.skipUnless(HAS_NUMPY, "requires numpy")
class DeLongAndBootstrapTests(unittest.TestCase):
    def test_delong_identical_scores(self) -> None:
        y = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
        scores = [0.1, 0.25, 0.4, 0.3, 0.6, 0.55, 0.7, 0.85, 0.9, 0.95]
        res = stats_eval.delong_roc_auc_test(y, scores, scores)
        self.assertAlmostEqual(res["auc_a"], res["auc_b"], places=12)
        self.assertEqual(res["delta_auc"], 0.0)
        self.assertEqual(res["z_stat"], 0.0)
        self.assertEqual(res["p_value"], 1.0)

    def test_delong_clearly_better_scores(self) -> None:
        import numpy as np

        rng = np.random.default_rng(2209)
        n_per_class = 80
        y = np.concatenate([np.zeros(n_per_class, dtype=int), np.ones(n_per_class, dtype=int)])
        # Model A separates classes strongly; Model B is near chance
        scores_a = np.concatenate([
            rng.normal(0.25, 0.15, size=n_per_class),
            rng.normal(0.80, 0.15, size=n_per_class),
        ])
        scores_b = rng.normal(0.50, 0.25, size=2 * n_per_class)

        res = stats_eval.delong_roc_auc_test(y, scores_a, scores_b)
        self.assertGreater(res["auc_a"], 0.90)
        self.assertGreater(res["delta_auc"], 0.25)
        self.assertGreater(res["z_stat"], 3.0)
        self.assertLess(res["p_value"], 0.01)

        if HAS_SKLEARN:
            from sklearn.metrics import roc_auc_score

            self.assertAlmostEqual(res["auc_a"], roc_auc_score(y, scores_a), places=12)
            self.assertAlmostEqual(res["auc_b"], roc_auc_score(y, scores_b), places=12)

    def test_delong_handles_ties_and_validates(self) -> None:
        y = [0, 0, 0, 1, 1, 1]
        a = [0.2, 0.5, 0.5, 0.5, 0.8, 0.9]
        b = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
        res = stats_eval.delong_roc_auc_test(y, a, b)
        self.assertAlmostEqual(res["auc_b"], 0.5, places=12)
        self.assertGreater(res["auc_a"], res["auc_b"])
        if HAS_SKLEARN:
            from sklearn.metrics import roc_auc_score

            self.assertAlmostEqual(res["auc_a"], roc_auc_score(y, a), places=12)

        with self.assertRaises(ValueError):
            stats_eval.delong_roc_auc_test([0, 0, 0], [0.1, 0.2, 0.3], [0.1, 0.2, 0.3])
        with self.assertRaises(ValueError):
            stats_eval.delong_roc_auc_test(y, [float("nan")] * 6, b)

    def test_cluster_bootstrap_ci_determinism_and_bounds(self) -> None:
        import numpy as np

        rng = np.random.default_rng(7)
        y_list = []
        s_list = []
        c_list = []
        for idx in range(10):
            # 10 spoof generator clusters (label=0) and 10 real speaker clusters (label=1)
            for _ in range(6):
                y_list.append(0)
                s_list.append(float(np.clip(rng.normal(0.30, 0.20), 0.0, 1.0)))
                c_list.append(f"gen_{idx}")
                y_list.append(1)
                s_list.append(float(np.clip(rng.normal(0.75, 0.20), 0.0, 1.0)))
                c_list.append(f"spk_{idx}")

        def acc_at_half(yt, sc):
            return float(np.mean((sc >= 0.5) == yt))

        res1 = stats_eval.cluster_bootstrap_ci(y_list, s_list, c_list, acc_at_half, n_boot=300, seed=2209)
        res2 = stats_eval.cluster_bootstrap_ci(y_list, s_list, c_list, acc_at_half, n_boot=300, seed=2209)
        self.assertEqual(res1, res2)
        self.assertEqual(res1["n_boot"], 300)
        self.assertEqual(res1["n_clusters"], 20)
        self.assertGreaterEqual(res1["ci_low"], 0.0)
        self.assertLessEqual(res1["ci_high"], 1.0)
        self.assertLessEqual(res1["ci_low"], res1["estimate"])
        self.assertLessEqual(res1["estimate"], res1["ci_high"])

    def test_paired_cluster_bootstrap_delta(self) -> None:
        import numpy as np

        rng = np.random.default_rng(11)
        y_list, sa_list, sb_list, c_list = [], [], [], []
        for idx in range(12):
            for _ in range(5):
                y_list.append(0)
                sa_list.append(float(np.clip(rng.normal(0.15, 0.10), 0.0, 1.0)))
                sb_list.append(float(np.clip(rng.normal(0.45, 0.20), 0.0, 1.0)))
                c_list.append(f"cluster_{idx}")  # mixed cluster (paired real+spoof)
                y_list.append(1)
                sa_list.append(float(np.clip(rng.normal(0.85, 0.10), 0.0, 1.0)))
                sb_list.append(float(np.clip(rng.normal(0.55, 0.20), 0.0, 1.0)))
                c_list.append(f"cluster_{idx}")

        def acc_at_half(yt, sc):
            return float(np.mean((sc >= 0.5) == yt))

        same = stats_eval.paired_cluster_bootstrap_delta(
            y_list, sa_list, sa_list, c_list, acc_at_half, n_boot=200, seed=2209
        )
        self.assertEqual(same["delta"], 0.0)
        self.assertEqual(same["p_value"], 1.0)
        self.assertEqual(same["n_clusters"], 12)

        diff = stats_eval.paired_cluster_bootstrap_delta(
            y_list, sa_list, sb_list, c_list, acc_at_half, n_boot=300, seed=2209
        )
        self.assertGreater(diff["delta"], 0.15)
        self.assertGreater(diff["ci_low"], 0.0)
        self.assertLess(diff["p_value"], 0.05)


class LoadScoresArchiveTests(unittest.TestCase):
    def test_load_scores_archive_gzip_and_jsonl_cluster_fallback(self) -> None:
        records = [
            {
                "clip_id": "real_01",
                "channel": "clean",
                "label": 1,
                "score": 0.92,
                "speaker_id": "spk_01",
                "generator": None,
                "family": None,
            },
            {
                "clip_id": "synth_gen",
                "channel": "clean",
                "label": 0,
                "score": 0.12,
                "speaker_id": None,
                "generator": "xtts_v2",
                "family": "neural_tts",
            },
            {
                "clip_id": "synth_fam",
                "channel": "clean",
                "label": 0,
                "score": 0.25,
                "speaker_id": None,
                "generator": None,
                "family": "vocoder_bank",
            },
            {
                "clip_id": "synth_unk",
                "channel": "clean",
                "label": 0,
                "score": 0.30,
                "speaker_id": None,
                "generator": None,
                "family": None,
            },
            {
                "clip_id": "real_g711",
                "channel": "g711_mulaw",
                "label": 1,
                "score": 0.81,
                "speaker_id": "spk_01",
                "generator": None,
                "family": None,
            },
        ]
        payload = "".join(json.dumps(r) + "\n" for r in records)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            gz_path = base / "eval.scores.jsonl.gz"
            jsonl_path = base / "eval.scores.jsonl"
            with gzip.open(gz_path, "wt", encoding="utf-8") as handle:
                handle.write(payload)
            jsonl_path.write_text(payload, encoding="utf-8")

            loaded_gz = stats_eval.load_scores_archive(gz_path)
            loaded_plain = stats_eval.load_scores_archive(jsonl_path)
            self.assertEqual(loaded_gz, loaded_plain)
            self.assertEqual(len(loaded_gz["rows"]), 5)
            self.assertEqual(
                loaded_gz["clusters"],
                ["spk_01", "xtts_v2", "vocoder_bank", "unknown", "spk_01"],
            )
            self.assertEqual([r["cluster"] for r in loaded_gz["rows"]], loaded_gz["clusters"])

            clean_only = stats_eval.load_scores_archive(gz_path, channel="clean")
            self.assertEqual(len(clean_only["rows"]), 4)
            self.assertEqual(clean_only["y_true"], [1, 0, 0, 0])
            self.assertEqual(clean_only["clusters"], ["spk_01", "xtts_v2", "vocoder_bank", "unknown"])

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_load_scores_archive_into_cluster_bootstrap_ci(self) -> None:
        import numpy as np

        records = []
        for idx in range(6):
            records.append({
                "clip_id": f"real_{idx}",
                "channel": "clean",
                "label": 1,
                "score": 0.80 + 0.02 * idx,
                "speaker_id": f"spk_{idx}",
                "generator": None,
                "family": None,
            })
            records.append({
                "clip_id": f"spoof_gen_{idx}",
                "channel": "clean",
                "label": 0,
                "score": 0.10 + 0.03 * idx,
                "speaker_id": None,
                "generator": f"gen_{idx % 3}",
                "family": "tts",
            })
        records.append({
            "clip_id": "spoof_fam_only",
            "channel": "clean",
            "label": 0,
            "score": 0.22,
            "speaker_id": None,
            "generator": None,
            "family": "legacy_vc",
        })
        records.append({
            "clip_id": "spoof_all_null",
            "channel": "clean",
            "label": 0,
            "score": 0.35,
            "speaker_id": None,
            "generator": None,
            "family": None,
        })

        with tempfile.TemporaryDirectory() as tmp:
            gz_path = Path(tmp) / "run.scores.jsonl.gz"
            with gzip.open(gz_path, "wt", encoding="utf-8") as handle:
                for row in records:
                    handle.write(json.dumps(row) + "\n")

            archive = stats_eval.load_scores_archive(gz_path)
            self.assertTrue(all(isinstance(c, str) and c for c in archive["clusters"]))
            self.assertIn("legacy_vc", archive["clusters"])
            self.assertIn("unknown", archive["clusters"])

            def acc_at_half(yt, sc):
                return float(np.mean((sc >= 0.5) == yt))

            ci = stats_eval.cluster_bootstrap_ci(
                archive["y_true"],
                archive["scores"],
                archive["clusters"],
                acc_at_half,
                n_boot=150,
                seed=2209,
            )
            self.assertEqual(ci["n_clusters"], 11)  # 6 speakers + 3 generators + legacy_vc + unknown
            self.assertEqual(ci["estimate"], 1.0)
            self.assertGreaterEqual(ci["ci_low"], 0.0)
            self.assertLessEqual(ci["ci_high"], 1.0)

            paired = stats_eval.paired_cluster_bootstrap_delta(
                archive["y_true"],
                archive["scores"],
                archive["scores"],
                archive["clusters"],
                acc_at_half,
                n_boot=100,
                seed=2209,
            )
            self.assertEqual(paired["delta"], 0.0)
            self.assertEqual(paired["p_value"], 1.0)


class CompareRunsTests(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPTS / "compare_runs.py"), *args],
            capture_output=True,
            text=True,
        )

    def test_compare_runs_generates_artifacts_and_warns_when_source_only_high(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            eval_m0 = base / "m0.json"
            eval_m1 = base / "m1.json"
            eval_m0.write_text(json.dumps(_sample_eval_payload(eer=0.14, roc_auc=0.91, bacc=0.84)), encoding="utf-8")
            eval_m1.write_text(json.dumps(_sample_eval_payload(eer=0.06, roc_auc=0.98, bacc=0.93)), encoding="utf-8")

            audit_open = base / "audit_open.json"
            audit_open.write_text(
                json.dumps({
                    "balanced_accuracy": {
                        "dev_clean": {"source_only": 0.92, "format_only": 0.50},
                        "test_clean": {"source_only": 0.89, "format_only": 0.51},
                    },
                    "shortcut_warning": True,
                }),
                encoding="utf-8",
            )

            out_dir = base / "report_open"
            proc = self._run_cli(
                "--runs", f"M0={eval_m0}",
                "--runs", f"M1={eval_m1}",
                "--shortcut-audit", str(audit_open),
                "--baseline", "M0",
                "--output-dir", str(out_dir),
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

            md_text = (out_dir / "report_card.md").read_text(encoding="utf-8")
            csv_text = (out_dir / "report_card.csv").read_text(encoding="utf-8")
            json_payload = json.loads((out_dir / "report_card.json").read_text(encoding="utf-8"))

            self.assertIn("KISAYOL UYARISI", md_text)
            self.assertEqual(json_payload["sci_01_status"], "OPEN")
            self.assertEqual(json_payload["baseline"], "M0")
            self.assertAlmostEqual(
                json_payload["deltas_vs_baseline"]["M1"]["clean"]["eer"], -0.08, places=6
            )

            # Provenance present across JSON and CSV
            self.assertEqual(json_payload["runs"][0]["provenance"]["score_mode"], "softmax")
            self.assertEqual(json_payload["runs"][0]["provenance"]["manifest_sha256"], "a" * 64)
            self.assertEqual(json_payload["runs"][0]["provenance"]["checkpoint_sha256"], "b" * 64)
            self.assertEqual(json_payload["runs"][0]["provenance"]["git"]["commit"], "1234567890abcdef")

            rows = list(csv.DictReader(csv_text.splitlines()))
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(r["sci_01_status"] == "OPEN" for r in rows))
            self.assertTrue(all(r["score_mode"] == "softmax" for r in rows))

            # Refuses overwrite
            overwrite = self._run_cli(
                "--runs", f"M0={eval_m0}",
                "--output-dir", str(out_dir),
            )
            self.assertNotEqual(overwrite.returncode, 0)

    def test_compare_runs_warns_when_shortcut_audit_omitted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            eval_m1 = base / "m1.json"
            eval_m1.write_text(json.dumps(_sample_eval_payload()), encoding="utf-8")
            out_dir = base / "report_unverified"

            proc = self._run_cli(
                "--runs", f"M1={eval_m1}",
                "--output-dir", str(out_dir),
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            md_text = (out_dir / "report_card.md").read_text(encoding="utf-8")
            json_payload = json.loads((out_dir / "report_card.json").read_text(encoding="utf-8"))

            self.assertIn("KISAYOL UYARISI", md_text)
            self.assertEqual(json_payload["sci_01_status"], "UNVERIFIED")

    def test_compare_runs_pass_and_acoustic_warning_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            eval_m1 = base / "m1.json"
            eval_m1.write_text(json.dumps(_sample_eval_payload()), encoding="utf-8")

            audit_pass = base / "audit_pass.json"
            audit_pass.write_text(
                json.dumps({
                    "balanced_accuracy": {
                        "dev_clean": {"source_only": 0.52, "format_only": 0.50},
                        "test_clean": {"source_only": 0.54, "format_only": 0.55},
                    },
                    "acoustic_shortcut_warning": False,
                }),
                encoding="utf-8",
            )
            out_pass = base / "report_pass"
            proc_pass = self._run_cli(
                "--runs", f"M1={eval_m1}",
                "--shortcut-audit", str(audit_pass),
                "--output-dir", str(out_pass),
            )
            self.assertEqual(proc_pass.returncode, 0, proc_pass.stderr)
            self.assertEqual(
                json.loads((out_pass / "report_card.json").read_text(encoding="utf-8"))["sci_01_status"],
                "PASS",
            )
            self.assertNotIn("KISAYOL UYARISI", (out_pass / "report_card.md").read_text(encoding="utf-8"))

            # Acoustic shortcut warning triggers OPEN even when metadata scores pass
            audit_acoustic = base / "audit_acoustic.json"
            audit_acoustic.write_text(
                json.dumps({
                    "balanced_accuracy": {
                        "dev_clean": {"source_only": 0.51, "format_only": 0.50},
                    },
                    "acoustic_shortcut_warning": True,
                }),
                encoding="utf-8",
            )
            out_ac = base / "report_acoustic"
            proc_ac = self._run_cli(
                "--runs", f"M1={eval_m1}",
                "--shortcut-audit", str(audit_acoustic),
                "--output-dir", str(out_ac),
            )
            self.assertEqual(proc_ac.returncode, 0, proc_ac.stderr)
            self.assertEqual(
                json.loads((out_ac / "report_card.json").read_text(encoding="utf-8"))["sci_01_status"],
                "OPEN",
            )
            self.assertIn("KISAYOL UYARISI", (out_ac / "report_card.md").read_text(encoding="utf-8"))


class StreamingAdditionsTests(unittest.TestCase):
    def test_flush_pads_short_clip_and_handles_trailing_remainder(self) -> None:
        # Short clip (< 64600 samples)
        stream = RemoteAudioWindows()
        self.assertEqual(stream.feed_pcm16le(_pcm(3000, 20_000), 0), [])
        flushed = stream.flush(pad_short=True)
        self.assertEqual(len(flushed), 1)
        self.assertEqual(flushed[0].start_sample, 0)
        self.assertEqual(flushed[0].end_sample, 20_000)
        self.assertEqual(len(flushed[0].pcm), WINDOW_SAMPLES)
        # Second flush emits nothing
        self.assertEqual(stream.flush(pad_short=True), [])

        # pad_short=False discards short clip
        stream_nopad = RemoteAudioWindows()
        stream_nopad.feed_pcm16le(_pcm(3000, 20_000), 0)
        self.assertEqual(stream_nopad.flush(pad_short=False), [])

        # Exact 1-window clip does not emit duplicate on flush
        stream_exact = RemoteAudioWindows()
        win_exact = stream_exact.feed_pcm16le(_pcm(3000, WINDOW_SAMPLES), 0)
        self.assertEqual(len(win_exact), 1)
        self.assertEqual(stream_exact.flush(pad_short=True), [])

        # Clip with uncovered trailing remainder emits one final window
        stream_rem = RemoteAudioWindows()
        win_rem = stream_rem.feed_pcm16le(_pcm(3000, WINDOW_SAMPLES + 8_000), 0)
        self.assertEqual(len(win_rem), 1)
        flushed_rem = stream_rem.flush(pad_short=True)
        self.assertEqual(len(flushed_rem), 1)
        self.assertEqual(flushed_rem[0].start_sample, HOP_SAMPLES)
        self.assertEqual(flushed_rem[0].end_sample, WINDOW_SAMPLES + 8_000)
        self.assertEqual(len(flushed_rem[0].pcm), WINDOW_SAMPLES)

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_temperature_and_score_batch(self) -> None:
        import torch

        class BatchDummyModel(torch.nn.Module):
            def forward(self, audio):
                # Use first sample value to produce distinct logits per item in batch
                scale = audio[:, 0] * 10.0
                logits = torch.stack([-scale, scale], dim=1)
                return None, logits

        model = BatchDummyModel()
        for bad_temp in (0.0, -1.0, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                TorchWindowScorer(model, "cpu", 0.5, temperature=bad_temp)

        w_pos = AudioWindow(0, WINDOW_SAMPLES, (0.2,) + (0.0,) * (WINDOW_SAMPLES - 1))
        w_neg = AudioWindow(HOP_SAMPLES, HOP_SAMPLES + WINDOW_SAMPLES, (-0.2,) + (0.0,) * (WINDOW_SAMPLES - 1))

        scorer_t1 = TorchWindowScorer(model, "cpu", 0.5, temperature=1.0)
        scorer_t4 = TorchWindowScorer(model, "cpu", 0.5, temperature=4.0)
        # Higher temperature softens probability toward 0.5
        s_t1 = scorer_t1.score(w_pos)["genuine_score"]
        s_t4 = scorer_t4.score(w_pos)["genuine_score"]
        self.assertGreater(s_t1, s_t4)
        self.assertGreater(s_t4, 0.5)

        batched = scorer_t1.score_batch([w_pos, w_neg, w_pos], batch_size=2)
        self.assertEqual(len(batched), 3)
        self.assertAlmostEqual(batched[0]["genuine_score"], s_t1, places=6)
        self.assertFalse(batched[0]["flagged"])
        self.assertTrue(batched[1]["flagged"])
        self.assertEqual(scorer_t1.score_batch([]), [])

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_llr_score_mode_and_unbounded_threshold(self) -> None:
        import torch

        class PairLogitModel(torch.nn.Module):
            def forward(self, audio):
                # First sample encodes desired LLR/2 so logit1 - logit0 == audio[:, 0] * 2
                half_llr = audio[:, 0]
                logits = torch.stack([-half_llr, half_llr], dim=1)
                return None, logits

        model = PairLogitModel()
        with self.assertRaises(ValueError):
            TorchWindowScorer(model, "cpu", 0.5, score_mode="invalid")
        for bad_thresh in (float("nan"), float("inf"), float("-inf"), True):
            with self.assertRaises(ValueError):
                TorchWindowScorer(model, "cpu", bad_thresh, score_mode="llr")

        scorer = TorchWindowScorer(model, "cpu", -0.5, temperature=1.0, score_mode="llr")
        self.assertEqual(scorer.score_mode, "llr")
        self.assertEqual(scorer.threshold, -0.5)

        w_genuine = AudioWindow(0, WINDOW_SAMPLES, (-0.1,) + (0.0,) * (WINDOW_SAMPLES - 1))  # llr = -0.2 >= -0.5
        w_boundary = AudioWindow(HOP_SAMPLES, HOP_SAMPLES + WINDOW_SAMPLES, (-0.25,) + (0.0,) * (WINDOW_SAMPLES - 1))  # llr = -0.5
        w_spoof = AudioWindow(2 * HOP_SAMPLES, 2 * HOP_SAMPLES + WINDOW_SAMPLES, (-1.0,) + (0.0,) * (WINDOW_SAMPLES - 1))  # llr = -2.0 < -0.5

        res_gen = scorer.score(w_genuine)
        self.assertAlmostEqual(res_gen["genuine_score"], -0.2, places=5)
        expected_prob = 1.0 / (1.0 + math.exp(0.2))
        self.assertAlmostEqual(res_gen["genuine_prob"], expected_prob, places=5)
        self.assertAlmostEqual(res_gen["spoof_prob"], 1.0 - expected_prob, places=5)
        self.assertFalse(res_gen["flagged"])

        res_bnd = scorer.score(w_boundary)
        self.assertAlmostEqual(res_bnd["genuine_score"], -0.5, places=5)
        self.assertFalse(res_bnd["flagged"])

        res_spoof = scorer.score(w_spoof)
        self.assertAlmostEqual(res_spoof["genuine_score"], -2.0, places=5)
        self.assertTrue(res_spoof["flagged"])

        # Temperature scales LLR: (-2.0) / 2.0 == -1.0
        scorer_t2 = TorchWindowScorer(model, "cpu", -0.5, temperature=2.0, score_mode="llr")
        batched = scorer_t2.score_batch([w_genuine, w_spoof], batch_size=2)
        self.assertAlmostEqual(batched[0]["genuine_score"], -0.1, places=5)
        self.assertFalse(batched[0]["flagged"])
        self.assertAlmostEqual(batched[1]["genuine_score"], -1.0, places=5)
        self.assertTrue(batched[1]["flagged"])
        self.assertAlmostEqual(batched[1]["genuine_prob"], 1.0 / (1.0 + math.exp(1.0)), places=5)
        self.assertAlmostEqual(batched[1]["spoof_prob"], 1.0 - batched[1]["genuine_prob"], places=5)


class PredictHelpersAndCliTests(unittest.TestCase):
    def test_verdict_aggregation_and_html_report(self) -> None:
        abstain = predict.aggregate_window_scores([], 0.5)
        self.assertEqual(abstain["verdict"], "ABSTAIN_NO_SPEECH")
        self.assertIsNone(abstain["spoof_probability"])

        spoof = predict.aggregate_window_scores(
            [
                {"start_sample": 0, "end_sample": WINDOW_SAMPLES, "genuine_score": 0.2, "flagged": True},
                {"start_sample": HOP_SAMPLES, "end_sample": HOP_SAMPLES + WINDOW_SAMPLES, "genuine_score": 0.3, "flagged": True},
            ],
            threshold=0.5,
        )
        self.assertEqual(spoof["verdict"], "SPOOF")
        self.assertAlmostEqual(spoof["genuine_probability"], 0.25, places=6)
        self.assertAlmostEqual(spoof["spoof_probability"], 0.75, places=6)

        result = {
            **spoof,
            "threshold": 0.5,
            "spoof_threshold": 0.5,
            "threshold_source": "lock",
            "temperature": 1.0,
            "inference_seconds": 0.12,
            "rtf": 0.024,
            "audio": {
                "name": "demo.wav",
                "duration_s": 5.0,
                "decode_backend": "soundfile",
                "sha256": "1" * 64,
            },
            "provenance": {
                "checkpoint_sha256": "2" * 64,
                "config_sha256": "3" * 64,
                "lock_sha256": "4" * 64,
                "device": "cpu",
                "git": {"commit": "abcdef123456", "dirty": False},
            },
        }
        terminal = predict.render_terminal_summary(result)
        self.assertIn("SPOOF", terminal)
        self.assertIn("RTF", terminal)

        html_doc = predict.render_html_report(result)
        self.assertIn("<svg", html_doc)
        self.assertIn("Spoof Threshold", html_doc)
        self.assertIn("Provenance", html_doc)
        self.assertIn("2" * 64, html_doc)

    def test_load_threshold_lock_verifies_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            weights = base / "model.pth"
            config = base / "config.json"
            lock_file = base / "lock.json"
            weights.write_bytes(b"fake-weights")
            config.write_text('{"model_config": {"nb_samp": 64600}}', encoding="utf-8")
            lock_file.write_text(
                json.dumps({
                    "version": "genuine-softmax-threshold-v1",
                    "checkpoint_sha256": sha256_file(weights),
                    "config_sha256": sha256_file(config),
                    "threshold": 0.62,
                    "threshold_selected_on": "clean dev",
                }),
                encoding="utf-8",
            )
            loaded = predict.load_threshold_lock(lock_file, weights, config)
            self.assertEqual(loaded["threshold"], 0.62)
            self.assertEqual(loaded["score_mode"], "softmax")

            # LLR lock supports unbounded finite thresholds (e.g. negative)
            llr_lock = base / "llr_lock.json"
            llr_lock.write_text(
                json.dumps({
                    "version": "genuine-llr-threshold-v1",
                    "score_mode": "llr",
                    "checkpoint_sha256": sha256_file(weights),
                    "config_sha256": sha256_file(config),
                    "threshold": -0.5,
                    "threshold_selected_on": "clean dev llr",
                }),
                encoding="utf-8",
            )
            loaded_llr = predict.load_threshold_lock(llr_lock, weights, config)
            self.assertEqual(loaded_llr["threshold"], -0.5)
            self.assertEqual(loaded_llr["score_mode"], "llr")

            # Softmax lock rejects out-of-range thresholds
            bad_softmax_lock = base / "bad_softmax_lock.json"
            bad_softmax_lock.write_text(
                json.dumps({
                    "version": "genuine-softmax-threshold-v1",
                    "checkpoint_sha256": sha256_file(weights),
                    "config_sha256": sha256_file(config),
                    "threshold": -0.5,
                }),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                predict.load_threshold_lock(bad_softmax_lock, weights, config)

            weights.write_bytes(b"tampered-weights")
            with self.assertRaises(ValueError):
                predict.load_threshold_lock(lock_file, weights, config)

    @unittest.skipUnless(HAS_PREDICT_DEPS, "requires torch, numpy, soundfile, scipy")
    def test_run_prediction_end_to_end_on_8khz_wav(self) -> None:
        import torch

        class TinyPredictModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.bias = torch.nn.Parameter(torch.tensor([-2.0, 2.0]))

            def forward(self, audio):
                return audio, self.bias.unsqueeze(0).expand(audio.shape[0], -1)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            wav_8k = base / "phone_8k.wav"
            with wave.open(str(wav_8k), "wb") as wf:
                wf.setparams((1, 2, 8000, 0, "NONE", ""))
                wf.writeframes(_pcm(4000, 16_000))  # 2.0s at 8 kHz (short clip -> wrap-padded)

            weights = base / "best.pth"
            torch.save(TinyPredictModel().state_dict(), weights)
            config = base / "config.json"
            config.write_text(
                json.dumps({"model_config": {"nb_samp": WINDOW_SAMPLES, "architecture": "tiny"}}),
                encoding="utf-8",
            )
            lock_path = base / "lock.json"
            lock_path.write_text(
                json.dumps({
                    "version": "genuine-softmax-threshold-v1",
                    "checkpoint_sha256": sha256_file(weights),
                    "config_sha256": sha256_file(config),
                    "threshold": 0.5,
                }),
                encoding="utf-8",
            )

            with patch("train_turkish.build_model", side_effect=lambda cfg, dev: TinyPredictModel().to(dev)):
                result = predict.run_prediction(
                    audio_path=wav_8k,
                    weights_path=weights,
                    config_path=config,
                    lock_path=lock_path,
                    temperature=1.5,
                    device_name="cpu",
                )
            self.assertEqual(result["verdict"], "GENUINE")
            self.assertEqual(result["score_mode"], "softmax")
            self.assertEqual(result["total_windows"], 1)
            self.assertEqual(result["audio"]["original_sample_rate"], 8000)
            self.assertEqual(result["audio"]["sample_rate"], 16000)
            self.assertGreater(result["genuine_probability"], 0.5)
            self.assertLess(result["spoof_probability"], 0.5)

    @unittest.skipUnless(HAS_PREDICT_DEPS, "requires torch, numpy, soundfile, scipy")
    def test_run_prediction_llr_lock_temp_warning_and_no_overwrite(self) -> None:
        import torch

        class TinyLLRModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                # logit1 - logit0 = -0.2 (above -0.5 LLR threshold -> GENUINE)
                self.bias = torch.nn.Parameter(torch.tensor([0.1, -0.1]))

            def forward(self, audio):
                return audio, self.bias.unsqueeze(0).expand(audio.shape[0], -1)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            wav_path = base / "clip.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setparams((1, 2, 16000, 0, "NONE", ""))
                wf.writeframes(_pcm(4000, 32_000))

            weights = base / "best.pth"
            torch.save(TinyLLRModel().state_dict(), weights)
            config = base / "config.json"
            config.write_text(
                json.dumps({"model_config": {"nb_samp": WINDOW_SAMPLES, "architecture": "tiny"}}),
                encoding="utf-8",
            )

            llr_lock = base / "llr_lock.json"
            llr_lock.write_text(
                json.dumps({
                    "version": "genuine-llr-threshold-v1",
                    "score_mode": "llr",
                    "checkpoint_sha256": sha256_file(weights),
                    "config_sha256": sha256_file(config),
                    "threshold": -0.5,
                    "threshold_selected_on": "clean dev llr",
                }),
                encoding="utf-8",
            )

            with patch("train_turkish.build_model", side_effect=lambda cfg, dev: TinyLLRModel().to(dev)):
                result = predict.run_prediction(
                    audio_path=wav_path,
                    weights_path=weights,
                    config_path=config,
                    lock_path=llr_lock,
                    device_name="cpu",
                )
            self.assertEqual(result["score_mode"], "llr")
            self.assertEqual(result["verdict"], "GENUINE")
            self.assertAlmostEqual(result["genuine_score"], -0.2, places=5)
            expected_gen_prob = 1.0 / (1.0 + math.exp(0.2))
            self.assertAlmostEqual(result["genuine_probability"], expected_gen_prob, places=5)
            self.assertAlmostEqual(result["spoof_probability"], 1.0 - expected_gen_prob, places=5)
            self.assertAlmostEqual(
                result["spoof_threshold"],
                1.0 - (1.0 / (1.0 + math.exp(0.5))),
                places=5,
            )
            self.assertIn("Genuine LLR", predict.render_terminal_summary(result))
            self.assertIn("Genuine LLR Threshold", predict.render_html_report(result))

            # Softmax lock with threshold != 0.5 and temperature != 1.0 warns on stderr
            softmax_lock = base / "softmax_lock.json"
            softmax_lock.write_text(
                json.dumps({
                    "version": "genuine-softmax-threshold-v1",
                    "checkpoint_sha256": sha256_file(weights),
                    "config_sha256": sha256_file(config),
                    "threshold": 0.65,
                }),
                encoding="utf-8",
            )
            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                with patch("train_turkish.build_model", side_effect=lambda cfg, dev: TinyLLRModel().to(dev)):
                    predict.run_prediction(
                        audio_path=wav_path,
                        weights_path=weights,
                        config_path=config,
                        lock_path=softmax_lock,
                        temperature=2.0,
                        device_name="cpu",
                    )
            self.assertIn("WARNING", stderr_buf.getvalue())
            self.assertIn("decision boundary", stderr_buf.getvalue())

            # Matching temperature in lock suppresses the warning
            softmax_lock_matched = base / "softmax_lock_matched.json"
            softmax_lock_matched.write_text(
                json.dumps({
                    "version": "genuine-softmax-threshold-v1",
                    "checkpoint_sha256": sha256_file(weights),
                    "config_sha256": sha256_file(config),
                    "threshold": 0.65,
                    "temperature": 2.0,
                }),
                encoding="utf-8",
            )
            stderr_matched = io.StringIO()
            with contextlib.redirect_stderr(stderr_matched):
                with patch("train_turkish.build_model", side_effect=lambda cfg, dev: TinyLLRModel().to(dev)):
                    predict.run_prediction(
                        audio_path=wav_path,
                        weights_path=weights,
                        config_path=config,
                        lock_path=softmax_lock_matched,
                        temperature=2.0,
                        device_name="cpu",
                    )
            self.assertEqual(stderr_matched.getvalue(), "")

            # CLI refuses overwrite unless --overwrite is provided
            out_json = base / "report.json"
            out_html = base / "report.html"
            out_json.write_text("existing-json", encoding="utf-8")
            out_html.write_text("existing-html", encoding="utf-8")

            cli_args = [
                str(wav_path),
                "--weights", str(weights),
                "--config", str(config),
                "--lock", str(llr_lock),
                "--device", "cpu",
                "--json-output", str(out_json),
                "--html-report", str(out_html),
            ]
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    predict.main(cli_args)
            self.assertNotEqual(cm.exception.code, 0)
            self.assertEqual(out_json.read_text(encoding="utf-8"), "existing-json")
            self.assertEqual(out_html.read_text(encoding="utf-8"), "existing-html")

            with contextlib.redirect_stdout(io.StringIO()):
                with patch("train_turkish.build_model", side_effect=lambda cfg, dev: TinyLLRModel().to(dev)):
                    rc = predict.main([*cli_args, "--overwrite"])
            self.assertEqual(rc, 0)
            saved = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(saved["score_mode"], "llr")
            self.assertEqual(saved["verdict"], "GENUINE")
            self.assertIn("<svg", out_html.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
