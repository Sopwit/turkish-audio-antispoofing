"""Unit tests for Turkish channel evaluation hardening, LLR mode, and score archiving."""

from __future__ import annotations

import gzip
import importlib.util
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

DEPENDENCIES = ("torch", "numpy", "soundfile", "sklearn")
HAS_MODEL_RUNTIME = all(importlib.util.find_spec(name) for name in DEPENDENCIES)


def _write_wav(path: Path, sample_byte: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setparams((1, 2, 16000, 0, "NONE", ""))
        handle.writeframes(bytes([sample_byte, 0]) * 8)


@unittest.skipUnless(HAS_MODEL_RUNTIME, "requires the local ML runtime")
class EvaluateTurkishChannelsTests(unittest.TestCase):
    def setUp(self) -> None:
        import torch

        class TinyModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(8, 2)
                with torch.no_grad():
                    self.linear.weight.fill_(0.0)
                    self.linear.weight[0, 0] = -10.0
                    self.linear.weight[1, 0] = 10.0
                    self.linear.bias.copy_(torch.tensor([0.5, -0.5]))

            def forward(self, audio):
                return audio, self.linear(audio)

        self.model_cls = TinyModel
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.config = self.folder / "model.json"
        self.config.write_text(
            json.dumps({
                "model_config": {"nb_samp": 8, "architecture": "test"},
                "num_epochs": 1,
                "batch_size": 2,
                "optim_config": {"base_lr": 0.001, "weight_decay": 0.001},
            }),
            encoding="utf-8",
        )
        self.weights_dir = self.folder / "run_seed_42"
        self.weights_dir.mkdir()
        self.weights = self.weights_dir / "best.pth"
        torch.save(self.model_cls().state_dict(), self.weights)
        (self.weights_dir / "metrics.json").write_text(
            json.dumps({"seed": 42}),
            encoding="utf-8",
        )

        self.dev_rows = []
        self.test_rows = []
        for split, bucket in (("dev", self.dev_rows), ("test", self.test_rows)):
            for idx, label in enumerate((0, 0, 1, 1)):
                wav_path = self.folder / "audio" / f"{split}-{idx}.wav"
                _write_wav(wav_path, sample_byte=1 + 50 * label)
                bucket.append({
                    "clip_id": f"{split}-{idx}",
                    "path": str(wav_path),
                    "split": split,
                    "label": label,
                    "source": "CommonVoice_TR" if label == 1 else "MLAAD",
                    "generator": None if label == 1 else "xtts",
                    "family": None if label == 1 else "neural_tts",
                    "speaker_id": f"spk-{idx}" if label == 1 else None,
                    "speaker_roles": (
                        {"source": {"id": f"person-{idx}", "verified": True}}
                        if label == 1
                        else None
                    ),
                    "duration_bin": "3-5s",
                })
        self.manifest = self.folder / "manifest.jsonl"
        self.manifest.write_text(
            "".join(json.dumps(row) + "\n" for row in (self.dev_rows + self.test_rows)),
            encoding="utf-8",
        )

    def test_metrics_handles_speaker_roles_none_and_unverified_source(self) -> None:
        import evaluate_turkish_channels as evaluator

        rows = [
            {"label": 0, "family": "tts", "speaker_roles": None},
            {"label": 1, "speaker_id": "legacy_spk", "speaker_roles": None},
            {"label": 1, "speaker_id": None, "speaker_roles": {"source": {"id": "unverified_spk", "verified": False}}},
        ]
        res = evaluator.metrics(rows, [0.1, 0.9, 0.2], threshold=0.5)
        self.assertEqual(res["records"], 3)
        # Only 1 of 2 real rows has a usable speaker (unverified_spk must NOT be counted)
        self.assertIsNone(res["speaker_macro_false_alarm"])
        self.assertIn("brier_score", res)
        self.assertIn("ece_10bin", res)
        self.assertIn("min_dcf_symmetric", res)
        self.assertIn("min_dcf_callcenter", res)

        # When both real rows are verified or have speaker_id, macro false alarm is computed
        rows_verified = [
            {"label": 0, "family": "tts", "speaker_roles": None},
            {"label": 1, "speaker_id": "spk_a", "speaker_roles": None},
            {"label": 1, "speaker_id": None, "speaker_roles": {"source": {"id": "spk_b", "verified": True}}},
        ]
        res_verified = evaluator.metrics(rows_verified, [0.1, 0.9, 0.2], threshold=0.5)
        self.assertAlmostEqual(res_verified["speaker_macro_false_alarm"], 0.5)

    def test_external_real_ignores_unverified_speaker_roles_source_id(self) -> None:
        import evaluate_turkish_channels as evaluator

        unverified_rows = [
            {"label": 1, "speaker_id": None, "speaker_roles": {"source": {"id": "fake_id", "verified": False}}},
            {"label": 1, "speaker_id": None, "speaker_roles": None},
        ]
        ext = evaluator.external_real_metrics(unverified_rows, [0.9, 0.2], threshold=0.5, manifest_sha256="abc")
        self.assertEqual(ext["speaker_count"], 0)
        self.assertIsNone(ext["speaker_macro_false_alarm"])
        self.assertAlmostEqual(ext["false_alarm_on_real"], 0.5)

        verified_rows = [
            {"label": 1, "speaker_id": None, "speaker_roles": {"source": {"id": "p1", "verified": True}}},
            {"label": 1, "speaker_id": None, "speaker_roles": {"source": {"id": "p2", "verified": True}}},
        ]
        ext_verified = evaluator.external_real_metrics(verified_rows, [0.9, 0.2], threshold=0.5, manifest_sha256="abc")
        self.assertEqual(ext_verified["speaker_count"], 2)
        self.assertAlmostEqual(ext_verified["speaker_macro_false_alarm"], 0.5)

    def test_load_lock_tamper_rejection(self) -> None:
        import evaluate_turkish_channels as evaluator

        fp = {
            "version": evaluator.LOCK_VERSION,
            "checkpoint_sha256": "ckpt_hash",
            "config_sha256": "cfg_hash",
            "arm": "M1",
        }
        valid = {
            **fp,
            "threshold": 0.45,
            "dev_membership_hashes": ["hash1"],
            "threshold_selected_on": "clean dev",
            "dev_records": 10,
        }
        lock_path = self.folder / "lock.json"
        lock_path.write_text(json.dumps(valid), encoding="utf-8")
        self.assertEqual(evaluator.load_lock(lock_path, fp)["threshold"], 0.45)

        tampered_cases = [
            {**valid, "checkpoint_sha256": "tampered"},
            {**valid, "arm": "M2"},
            {**valid, "version": evaluator.LOCK_VERSION_LLR},
            {**valid, "threshold": -0.1},
            {**valid, "threshold": 1.2},
            {**valid, "threshold": True},
            {**valid, "dev_membership_hashes": []},
            {**valid, "dev_records": 0},
            {k: v for k, v in valid.items() if k != "dev_membership_hashes"},
        ]
        for bad in tampered_cases:
            lock_path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                evaluator.load_lock(lock_path, fp)

        # LLR lock allows negative / unbounded finite thresholds
        fp_llr = {**fp, "version": evaluator.LOCK_VERSION_LLR}
        valid_llr = {**valid, "version": evaluator.LOCK_VERSION_LLR, "threshold": -1.75}
        lock_path.write_text(json.dumps(valid_llr), encoding="utf-8")
        self.assertEqual(evaluator.load_lock(lock_path, fp_llr)["threshold"], -1.75)

    def test_save_scores_and_custom_channels_and_seed_git_metadata(self) -> None:
        import evaluate_turkish_channels as evaluator
        from reproducibility import sha256_file

        # Build two custom channel manifests: one using NAME, one using real_NAME
        amr_path = self.folder / "amr_nb.jsonl"
        mp3_path = self.folder / "mp3_32k.jsonl"
        for ch_name, manifest_path, ch_field in (
            ("amr_nb", amr_path, "amr_nb"),
            ("mp3_32k", mp3_path, "real_mp3_32k"),
        ):
            rows = []
            for row in self.test_rows:
                ch_wav = self.folder / ch_name / f"{row['clip_id']}.wav"
                _write_wav(ch_wav, sample_byte=1 + 50 * row["label"])
                rows.append({**row, "path": str(ch_wav), "channel": ch_field})
            manifest_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

        lock_path = self.folder / "lock.json"
        report1 = self.folder / "report1.json"
        report2 = self.folder / "report2.json"
        scores1 = self.folder / "scores1.jsonl.gz"
        scores2 = self.folder / "scores2.jsonl.gz"

        base = [
            "evaluate",
            "--manifest", str(self.manifest),
            "--config", str(self.config),
            "--weights", str(self.weights),
        ]
        with patch.object(evaluator, "build_model", side_effect=lambda *_: self.model_cls()):
            with patch.object(sys, "argv", base + ["--freeze", "--output", str(lock_path)]):
                self.assertEqual(evaluator.main(), 0)

            for report_path, scores_path, extra in (
                (report1, scores1, []),
                (report2, scores2, ["--seed", "999"]),
            ):
                argv = base + [
                    "--lock", str(lock_path),
                    "--output", str(report_path),
                    "--channel", f"amr_nb={amr_path}",
                    "--channel", f"mp3_32k={mp3_path}",
                    "--save-scores", str(scores_path),
                ] + extra
                with patch.object(sys, "argv", argv):
                    self.assertEqual(evaluator.main(), 0)

        data1 = json.loads(report1.read_text(encoding="utf-8"))
        data2 = json.loads(report2.read_text(encoding="utf-8"))

        # Seed auto-resolved from sibling metrics.json (42), or overridden by --seed (999)
        self.assertEqual(data1["seed"], 42)
        self.assertEqual(data2["seed"], 999)
        self.assertIn("git", data1)
        self.assertIn("commit", data1["git"])
        self.assertIn("dirty", data1["git"])

        # Custom channels present with change_from_clean and manifest hashes
        self.assertEqual(set(data1["test"].keys()), {"clean", "amr_nb", "mp3_32k"})
        self.assertEqual(set(data1["channel_manifest_sha256"].keys()), {"amr_nb", "mp3_32k"})
        self.assertIn("change_from_clean", data1["test"]["amr_nb"])
        self.assertIn("brier_score", data1["test"]["clean"])
        self.assertIn("ece_10bin", data1["test"]["clean"])
        self.assertIn("min_dcf_symmetric", data1["test"]["clean"])
        self.assertIn("min_dcf_callcenter", data1["test"]["clean"])

        # Deterministic gzipped per-clip score archive with exact required fields
        self.assertEqual(data1["scores_sha256"], sha256_file(scores1))
        self.assertEqual(data1["scores_sha256"], data2["scores_sha256"])
        archived = [
            json.loads(line)
            for line in gzip.decompress(scores1.read_bytes()).decode("utf-8").splitlines()
        ]
        self.assertEqual(len(archived), 4 * 3)  # 4 clips x 3 conditions
        expected_fields = {
            "clip_id", "channel", "label", "score",
            "speaker_id", "source", "generator", "family", "duration_bin",
        }
        for rec in archived:
            self.assertEqual(set(rec.keys()), expected_fields)
            self.assertEqual(rec["duration_bin"], "3-5s")

    def test_score_mode_llr_end_to_end_and_cross_mode_lock_rejection(self) -> None:
        import evaluate_turkish_channels as evaluator

        lock_llr = self.folder / "lock_llr.json"
        report_llr = self.folder / "report_llr.json"
        base = [
            "evaluate",
            "--manifest", str(self.manifest),
            "--config", str(self.config),
            "--weights", str(self.weights),
        ]

        def fake_llr(_model, rows, _samples, _bs, _dev, score_mode="softmax"):
            self.assertEqual(score_mode, "llr")
            return [-3.5 if row["label"] == 0 else 2.5 for row in rows]

        with patch.object(evaluator, "build_model", side_effect=lambda *_: self.model_cls()):
            # Real model forward pass produces raw logit differences in llr mode
            raw_llrs = evaluator.score(self.model_cls(), self.test_rows, 8, 2, "cpu", "llr")
            self.assertEqual(len(raw_llrs), 4)

            with patch.object(evaluator, "score", side_effect=fake_llr):
                with patch.object(sys, "argv", base + ["--freeze", "--score-mode", "llr", "--output", str(lock_llr)]):
                    self.assertEqual(evaluator.main(), 0)
                with patch.object(
                    sys, "argv",
                    base + ["--lock", str(lock_llr), "--score-mode", "llr", "--output", str(report_llr)],
                ):
                    self.assertEqual(evaluator.main(), 0)

            lock_data = json.loads(lock_llr.read_text(encoding="utf-8"))
            report_data = json.loads(report_llr.read_text(encoding="utf-8"))
            self.assertEqual(lock_data["version"], evaluator.LOCK_VERSION_LLR)
            self.assertEqual(report_data["score_mode"], "llr")
            self.assertAlmostEqual(report_data["threshold"], 2.5)
            self.assertIn("min_dcf_symmetric", report_data["test"]["clean"])
            self.assertIn("min_dcf_callcenter", report_data["test"]["clean"])
            self.assertNotIn("brier_score", report_data["test"]["clean"])
            self.assertNotIn("ece_10bin", report_data["test"]["clean"])

            # Softmax mode must reject an LLR lock
            with patch.object(
                sys, "argv",
                base + ["--lock", str(lock_llr), "--score-mode", "softmax", "--output", str(self.folder / "bad.json")],
            ):
                with self.assertRaises(ValueError):
                    evaluator.main()

    def test_arm_m1_accepts_best_dev_eer_and_rejects_early_fixed_step(self) -> None:
        import evaluate_turkish_channels as evaluator
        from aasist_protocol import config_fingerprint, sha256

        v2_manifest = self.folder / "manifest_v2.jsonl"
        v2_rows = [{**row, "schema_version": 2, "channel": "clean"} for row in (self.dev_rows + self.test_rows)]
        v2_manifest.write_text("".join(json.dumps(r) + "\n" for r in v2_rows), encoding="utf-8")

        fake_protocol = {
            "version": "aasist-l-experiments-v1",
            "initial_checkpoint_sha256": "init_sha256_stub",
            "base_config_fingerprint": config_fingerprint(self.config),
            "arms": {
                "M1": {"optimizer_steps": 1000, "batch_size": 8, "selection_metric": "eer", "training_views": ["clean"]},
            },
        }
        metrics_base = {
            "arm": "M1",
            "experiment": "aasist-l-experiments-v1",
            "checkpoint_sha256": sha256(self.weights),
            "initial_checkpoint_sha256": "init_sha256_stub",
            "manifest_sha256": sha256(v2_manifest),
            "optimizer_steps": 1000,
            "checkpoint_optimizer_steps": 500,
            "seed": 2209,
        }
        base_argv = [
            "evaluate",
            "--manifest", str(v2_manifest),
            "--config", str(self.config),
            "--weights", str(self.weights),
            "--arm", "M1",
        ]
        metrics_file = self.weights_dir / "metrics.json"
        lock_path = self.folder / "lock_m1_best_eer.json"
        report_path = self.folder / "report_m1_best_eer.json"

        with (
            patch.object(evaluator, "build_model", side_effect=lambda *_: self.model_cls()),
            patch.object(evaluator, "experiment_settings", return_value=fake_protocol),
        ):
            # best_dev_eer with checkpoint_optimizer_steps=500, optimizer_steps=1000 is accepted
            metrics_file.write_text(
                json.dumps({**metrics_base, "checkpoint_selection": "best_dev_eer"}),
                encoding="utf-8",
            )
            with patch.object(sys, "argv", base_argv + ["--freeze", "--output", str(lock_path)]):
                self.assertEqual(evaluator.main(), 0)
            with patch.object(sys, "argv", base_argv + ["--lock", str(lock_path), "--output", str(report_path)]):
                self.assertEqual(evaluator.main(), 0)

            # fixed-step (explicit or omitted checkpoint_selection) with checkpoint_optimizer_steps=500 is rejected
            for bad_meta in (
                {**metrics_base, "checkpoint_selection": "fixed_step"},
                metrics_base,
                {**metrics_base, "checkpoint_selection": "best_dev_eer", "checkpoint_optimizer_steps": 0},
                {**metrics_base, "checkpoint_selection": "best_dev_eer", "optimizer_steps": 500},
            ):
                metrics_file.write_text(json.dumps(bad_meta), encoding="utf-8")
                with patch.object(
                    sys, "argv",
                    base_argv + ["--freeze", "--output", str(self.folder / f"bad_{id(bad_meta)}.json")],
                ):
                    with self.assertRaises(SystemExit) as ctx:
                        evaluator.main()
                    self.assertNotEqual(ctx.exception.code, 0)

    def test_multi_crop_eval_flag_and_logit_averaging(self) -> None:
        import evaluate_turkish_channels as evaluator

        long_dev_rows = []
        long_test_rows = []
        for split, bucket in (("dev", long_dev_rows), ("test", long_test_rows)):
            for idx, label in enumerate((0, 0, 1, 1)):
                wav_path = self.folder / "long_audio" / f"{split}-{idx}.wav"
                wav_path.parent.mkdir(parents=True, exist_ok=True)
                # 24 samples (> nb_samp=8) so multi-crop extracts 3 overlapping windows.
                # Window 0 has sample_byte=1 (fake-like) while later windows encode label,
                # verifying that multi-crop actually averages logits beyond the first window.
                with wave.open(str(wav_path), "wb") as handle:
                    handle.setparams((1, 2, 16000, 0, "NONE", ""))
                    tail_byte = 1 + 80 * label
                    frames = bytes([1, 0]) * 8 + bytes([tail_byte, 0]) * 16
                    handle.writeframes(frames)
                bucket.append({
                    **self.dev_rows[idx],
                    "clip_id": f"long-{split}-{idx}",
                    "path": str(wav_path),
                    "split": split,
                    "label": label,
                })
        long_manifest = self.folder / "long_manifest.jsonl"
        long_manifest.write_text(
            "".join(json.dumps(row) + "\n" for row in (long_dev_rows + long_test_rows)),
            encoding="utf-8",
        )

        # Verify multi-crop scoring differs from single-crop on label=1 clips
        model = self.model_cls()
        single_scores = evaluator.score(model, long_test_rows, 8, 2, "cpu", "llr", multi_crop=False)
        multi_scores = evaluator.score(model, long_test_rows, 8, 2, "cpu", "llr", multi_crop=True)
        self.assertGreater(multi_scores[2], single_scores[2])

        lock_path = self.folder / "lock_mc.json"
        report_path = self.folder / "report_mc.json"
        base_argv = [
            "evaluate",
            "--manifest", str(long_manifest),
            "--config", str(self.config),
            "--weights", str(self.weights),
            "--multi-crop-eval",
        ]
        with patch.object(evaluator, "build_model", side_effect=lambda *_: self.model_cls()):
            with patch.object(sys, "argv", base_argv + ["--freeze", "--output", str(lock_path)]):
                self.assertEqual(evaluator.main(), 0)
            with patch.object(sys, "argv", base_argv + ["--lock", str(lock_path), "--output", str(report_path)]):
                self.assertEqual(evaluator.main(), 0)

        lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
        report_data = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertIs(lock_data["multi_crop_eval"], True)
        self.assertIs(report_data["multi_crop_eval"], True)


if __name__ == "__main__":
    unittest.main()
