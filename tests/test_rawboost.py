"""Unit tests for RawBoost / channel augmentations and v2 training recipe features."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

HAS_NUMPY_SCIPY = all(importlib.util.find_spec(name) for name in ("numpy", "scipy"))
HAS_TRAIN_RUNTIME = all(
    importlib.util.find_spec(name) for name in ("torch", "numpy", "scipy", "soundfile", "sklearn")
)


def _write_wav(path: Path, samples: list[int], sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setparams((1, 2, sample_rate, 0, "NONE", ""))
        raw = bytearray()
        for val in samples:
            clamped = max(-32768, min(32767, int(val)))
            raw.extend(clamped.to_bytes(2, byteorder="little", signed=True))
        handle.writeframes(bytes(raw))


class ExperimentV2ConfigTests(unittest.TestCase):
    def test_v2_config_documents_all_recipe_settings(self) -> None:
        config_path = SCRIPTS / "config" / "aasist-l-experiments-v2.json"
        self.assertTrue(config_path.is_file())
        spec = json.loads(config_path.read_text(encoding="utf-8"))
        self.assertEqual(spec["version"], "aasist-l-experiments-v2")
        recipe = spec["training_recipe"]
        self.assertEqual(recipe["checkpoint_selection"], "best_dev_eer")
        self.assertEqual(recipe["lr_scheduler"], "cosine")
        self.assertAlmostEqual(recipe["warmup_ratio"], 0.1)
        self.assertAlmostEqual(recipe["grad_clip"], 1.0)
        self.assertAlmostEqual(recipe["label_smoothing"], 0.05)
        self.assertTrue(recipe["freq_aug"])
        self.assertEqual(recipe["rawboost_algo"], 5)
        self.assertEqual(recipe["score_mode"], "llr")
        self.assertTrue(recipe["multi_crop_eval"])
        for arm_name in ("M1", "M2"):
            arm = spec["arms"][arm_name]
            self.assertEqual(arm["checkpoint_selection"], "best_dev_eer")
            self.assertEqual(arm["rawboost_algo"], 5)
            self.assertEqual(arm["score_mode"], "llr")
            self.assertTrue(arm["multi_crop_eval"])


@unittest.skipUnless(HAS_NUMPY_SCIPY, "requires numpy and scipy")
class RawBoostAugmentationTests(unittest.TestCase):
    def setUp(self) -> None:
        import numpy as np

        self.sr = 16000
        t = np.arange(self.sr, dtype=np.float32) / self.sr
        self.sine_1k = (0.4 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
        self.zeros = np.zeros(4000, dtype=np.float32)
        self.short = (0.3 * np.sin(np.linspace(0.0, 2.0 * np.pi, 16))).astype(np.float32)

    def test_rawboost_algos_1_to_5_deterministic_finite_shape(self) -> None:
        import numpy as np
        from rawboost import process_rawboost_feature

        for algo in (1, 2, 3, 4, 5):
            out_a = process_rawboost_feature(self.sine_1k, sr=self.sr, algo=algo, rng=np.random.default_rng(42))
            out_b = process_rawboost_feature(self.sine_1k, sr=self.sr, algo=algo, rng=np.random.default_rng(42))
            out_c = process_rawboost_feature(self.sine_1k, sr=self.sr, algo=algo, rng=np.random.default_rng(99))
            self.assertEqual(out_a.shape, self.sine_1k.shape)
            self.assertEqual(out_a.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(out_a)))
            np.testing.assert_array_equal(out_a, out_b)
            self.assertFalse(np.allclose(out_a, out_c), f"algo={algo} should vary across seeds")

            # Edge cases: silence and short clips stay finite with same shape
            for edge in (self.zeros, self.short):
                edge_out = process_rawboost_feature(edge, sr=self.sr, algo=algo, rng=np.random.default_rng(7))
                self.assertEqual(edge_out.shape, edge.shape)
                self.assertEqual(edge_out.dtype, np.float32)
                self.assertTrue(np.all(np.isfinite(edge_out)))

        # algo=0 is an exact no-op copy
        noop = process_rawboost_feature(self.sine_1k, sr=self.sr, algo=0, rng=42)
        np.testing.assert_array_equal(noop, self.sine_1k)
        with self.assertRaises(ValueError):
            process_rawboost_feature(self.sine_1k, sr=self.sr, algo=6)

    def test_g711_mulaw_and_alaw_roundtrips(self) -> None:
        import numpy as np
        from rawboost import g711_alaw_roundtrip, g711_mulaw_roundtrip

        for fn in (g711_mulaw_roundtrip, g711_alaw_roundtrip):
            out1 = fn(self.sine_1k)
            out2 = fn(self.sine_1k)
            self.assertEqual(out1.shape, self.sine_1k.shape)
            self.assertEqual(out1.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(out1)))
            self.assertLessEqual(float(np.max(np.abs(out1))), 1.0)
            np.testing.assert_array_equal(out1, out2)
            # Companding roundtrip closely tracks waveform while introducing 8-bit quantization
            max_err = float(np.max(np.abs(out1 - self.sine_1k)))
            self.assertGreater(max_err, 0.0)
            self.assertLess(max_err, 0.03)
            # Silence stays silent
            zero_out = fn(self.zeros)
            np.testing.assert_array_equal(zero_out, self.zeros)

    def test_random_gain_jitter(self) -> None:
        import numpy as np
        from rawboost import random_gain_jitter

        out1 = random_gain_jitter(self.sine_1k, db_range=(-6.0, 6.0), rng=np.random.default_rng(123))
        out2 = random_gain_jitter(self.sine_1k, db_range=(-6.0, 6.0), rng=np.random.default_rng(123))
        self.assertEqual(out1.shape, self.sine_1k.shape)
        self.assertEqual(out1.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(out1)))
        np.testing.assert_array_equal(out1, out2)

        peak_ratio = float(np.max(np.abs(out1)) / np.max(np.abs(self.sine_1k)))
        self.assertGreaterEqual(peak_ratio, 10.0 ** (-6.0 / 20.0) - 1e-4)
        self.assertLessEqual(peak_ratio, 10.0 ** (6.0 / 20.0) + 1e-4)

        with self.assertRaises(ValueError):
            random_gain_jitter(self.sine_1k, db_range=(6.0, -6.0))

    def test_random_telephone_bandpass(self) -> None:
        import numpy as np
        from rawboost import random_telephone_bandpass

        out1 = random_telephone_bandpass(self.sine_1k, sr=self.sr, rng=np.random.default_rng(11))
        out2 = random_telephone_bandpass(self.sine_1k, sr=self.sr, rng=np.random.default_rng(11))
        self.assertEqual(out1.shape, self.sine_1k.shape)
        self.assertEqual(out1.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(out1)))
        np.testing.assert_array_equal(out1, out2)

        # In-band 1 kHz passes cleanly; out-of-band 60 Hz & 6500 Hz are strongly attenuated
        t = np.arange(self.sr, dtype=np.float32) / self.sr
        low_tone = (0.4 * np.sin(2.0 * np.pi * 60.0 * t)).astype(np.float32)
        high_tone = (0.4 * np.sin(2.0 * np.pi * 6500.0 * t)).astype(np.float32)
        mid_rms = float(np.sqrt(np.mean(out1 ** 2)))
        low_rms = float(np.sqrt(np.mean(random_telephone_bandpass(low_tone, sr=self.sr, rng=11) ** 2)))
        high_rms = float(np.sqrt(np.mean(random_telephone_bandpass(high_tone, sr=self.sr, rng=11) ** 2)))
        self.assertGreater(mid_rms, 0.2)
        self.assertLess(low_rms, 0.05)
        self.assertLess(high_rms, 0.05)

        # Short waveform fallback works without crashing
        short_out = random_telephone_bandpass(self.short, sr=self.sr, rng=11)
        self.assertEqual(short_out.shape, self.short.shape)
        self.assertTrue(np.all(np.isfinite(short_out)))

    def test_random_packet_loss(self) -> None:
        import numpy as np
        from rawboost import random_packet_loss

        ones = np.ones(self.sr, dtype=np.float32) * 0.5
        out1 = random_packet_loss(ones, sr=self.sr, frame_ms=20.0, max_drop_rate=0.25, rng=np.random.default_rng(77))
        out2 = random_packet_loss(ones, sr=self.sr, frame_ms=20.0, max_drop_rate=0.25, rng=np.random.default_rng(77))
        self.assertEqual(out1.shape, ones.shape)
        self.assertEqual(out1.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(out1)))
        np.testing.assert_array_equal(out1, out2)
        # Dropped samples are exactly zero, surviving samples keep original value
        self.assertTrue(np.all((out1 == 0.0) | np.isclose(out1, 0.5)))

        # Zero drop rate is a no-op
        noop = random_packet_loss(ones, sr=self.sr, max_drop_rate=0.0, rng=77)
        np.testing.assert_array_equal(noop, ones)

    def test_apply_channel_aug_chain(self) -> None:
        import numpy as np
        from rawboost import apply_channel_aug_chain

        # Disabled chain returns exact float32 copy
        clean = apply_channel_aug_chain(self.sine_1k, sr=self.sr, rng=np.random.default_rng(5))
        np.testing.assert_array_equal(clean, self.sine_1k)

        # Full chain is deterministic, finite, and shape-preserving
        kwargs = dict(
            sr=self.sr,
            rawboost_algo=5,
            gain_db=6.0,
            prob_codec=1.0,
            prob_bandpass=1.0,
            prob_packet_loss=1.0,
        )
        out_a = apply_channel_aug_chain(self.sine_1k, rng=np.random.default_rng(2026), **kwargs)
        out_b = apply_channel_aug_chain(self.sine_1k, rng=np.random.default_rng(2026), **kwargs)
        self.assertEqual(out_a.shape, self.sine_1k.shape)
        self.assertEqual(out_a.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(out_a)))
        np.testing.assert_array_equal(out_a, out_b)
        self.assertFalse(np.allclose(out_a, self.sine_1k))


@unittest.skipUnless(HAS_TRAIN_RUNTIME, "requires torch, numpy, scipy, soundfile, and sklearn")
class TrainTurkishV2RecipeTests(unittest.TestCase):
    def setUp(self) -> None:
        import torch

        class FreqAugModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(16, 2)
                self.freq_aug_calls: list[bool] = []

            def forward(self, audio, Freq_aug: bool = False):
                self.freq_aug_calls.append(bool(Freq_aug))
                return audio, self.linear(audio)

        class PlainModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(16, 2)

            def forward(self, audio):
                return audio, self.linear(audio)

        self.freq_aug_model_cls = FreqAugModel
        self.plain_model_cls = PlainModel
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.config = self.folder / "model.json"
        self.config.write_text(
            json.dumps({
                "model_config": {"nb_samp": 16, "architecture": "test"},
                "num_epochs": 2,
                "batch_size": 2,
                "optim_config": {"base_lr": 0.01, "lr_min": 0.001, "weight_decay": 0.0001},
            }),
            encoding="utf-8",
        )
        rows = []
        for split, n_per_class in (("train", 3), ("dev", 2)):
            for label in (0, 1):
                for idx in range(n_per_class):
                    path = self.folder / "audio" / f"{split}-{label}-{idx}.wav"
                    # Make dev clips longer than nb_samp=16 so multi-crop yields 3 overlapping windows
                    length = 40 if (split == "dev" and idx == 0) else 16
                    amp = 4000 if label == 1 else -4000
                    _write_wav(path, [amp] * length)
                    rows.append({
                        "clip_id": f"{split}-{label}-{idx}",
                        "path": str(path),
                        "split": split,
                        "label": label,
                        "schema_version": 2,
                        "source": "CommonVoice_TR" if label == 1 else "MLAAD",
                    })
        self.manifest = self.folder / "manifest.jsonl"
        self.manifest.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def test_extract_eval_crops_and_cosine_scheduler(self) -> None:
        import numpy as np
        import torch
        import train_turkish as train

        short = np.arange(8, dtype=np.float32)
        short_crops = train.extract_eval_crops(short, samples=16, max_crops=3)
        self.assertEqual(len(short_crops), 1)
        self.assertEqual(short_crops[0].shape, (16,))

        exact = np.arange(16, dtype=np.float32)
        exact_crops = train.extract_eval_crops(exact, samples=16, max_crops=3)
        self.assertEqual(len(exact_crops), 1)

        long_wav = np.arange(40, dtype=np.float32)
        long_crops = train.extract_eval_crops(long_wav, samples=16, max_crops=3)
        self.assertEqual(len(long_crops), 3)
        np.testing.assert_array_equal(long_crops[0], np.arange(0, 16, dtype=np.float32))
        np.testing.assert_array_equal(long_crops[1], np.arange(12, 28, dtype=np.float32))
        np.testing.assert_array_equal(long_crops[2], np.arange(24, 40, dtype=np.float32))

        param = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.SGD([param], lr=1.0)
        sched = train.build_cosine_scheduler(opt, total_steps=10, warmup_ratio=0.2, lr_min_ratio=0.1)
        lrs = []
        for _ in range(10):
            lrs.append(opt.param_groups[0]["lr"])
            opt.step()
            sched.step()
        # 2 warmup steps: 0.5, 1.0; then cosine decay toward 0.1
        self.assertAlmostEqual(lrs[0], 0.5, places=5)
        self.assertAlmostEqual(lrs[1], 1.0, places=5)
        self.assertAlmostEqual(lrs[2], 1.0, places=5)
        self.assertGreater(lrs[2], lrs[-1])
        self.assertGreaterEqual(lrs[-1], 0.1)

    def test_v2_flags_end_to_end_and_metrics_recording(self) -> None:
        import train_turkish as train

        model_holder: list = []

        def make_model(*_):
            m = self.freq_aug_model_cls()
            model_holder.append(m)
            return m

        out_v2 = self.folder / "run-v2"
        argv = [
            "train",
            "--manifest", str(self.manifest),
            "--config", str(self.config),
            "--output", str(out_v2),
            "--device", "cpu",
            "--epochs", "2",
            "--batch-size", "4",
            "--best-eer",
            "--lr-scheduler", "cosine",
            "--warmup-ratio", "0.1",
            "--grad-clip", "1.0",
            "--label-smoothing", "0.05",
            "--freq-aug",
            "--rawboost-algo", "5",
            "--gain-jitter-db", "6.0",
            "--multi-crop-eval",
            "--score-mode", "llr",
            "--drop-last",
            "--seed", "2209",
        ]
        with patch.object(train, "build_model", side_effect=make_model), patch.object(sys, "argv", argv):
            self.assertEqual(train.main(), 0)

        metrics = json.loads((out_v2 / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["checkpoint_selection"], "best_dev_eer")
        self.assertEqual(metrics["selection_metric"], "eer")
        self.assertTrue(metrics["best_eer"])
        self.assertEqual(metrics["lr_scheduler"], "cosine")
        self.assertAlmostEqual(metrics["warmup_ratio"], 0.1)
        self.assertAlmostEqual(metrics["grad_clip"], 1.0)
        self.assertAlmostEqual(metrics["label_smoothing"], 0.05)
        self.assertTrue(metrics["freq_aug"])
        self.assertEqual(metrics["rawboost_algo"], 5)
        self.assertAlmostEqual(metrics["gain_jitter_db"], 6.0)
        self.assertTrue(metrics["multi_crop_eval"])
        self.assertEqual(metrics["score_mode"], "llr")
        self.assertTrue(metrics["drop_last"])
        self.assertIsNotNone(metrics["best_dev_eer"])
        # 6 train clips with batch_size=4 and --drop-last -> 1 batch/epoch -> 2 total steps
        self.assertEqual(metrics["optimizer_steps"], 2)
        # Freq_aug=True used during training, False during eval
        self.assertIn(True, model_holder[0].freq_aug_calls)
        self.assertIn(False, model_holder[0].freq_aug_calls)

    def test_freq_aug_safe_on_plain_model_and_best_eer_overrides_arm_fixed_step(self) -> None:
        import train_turkish as train

        # PlainModel lacks Freq_aug param; --freq-aug must still succeed
        out_plain = self.folder / "run-plain"
        argv_plain = [
            "train",
            "--manifest", str(self.manifest),
            "--config", str(self.config),
            "--output", str(out_plain),
            "--device", "cpu",
            "--epochs", "1",
            "--freq-aug",
        ]
        with patch.object(train, "build_model", side_effect=lambda *_: self.plain_model_cls()), \
                patch.object(sys, "argv", argv_plain):
            self.assertEqual(train.main(), 0)
        plain_metrics = json.loads((out_plain / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(plain_metrics["checkpoint_selection"], "best_dev")
        self.assertEqual(plain_metrics["score_mode"], "softmax")
        self.assertFalse(plain_metrics["best_eer"])

        # Simulate --arm M1 + --best-eer saving on lowest dev_eer (epoch 1) instead of final step (epoch 2)
        fake_protocol = {
            "version": "aasist-l-experiments-v1",
            "seeds": [2209],
            "base_config_fingerprint": train.config_fingerprint(self.config),
            "initial_checkpoint_sha256": "unused",
            "arms": {
                "M1": {
                    "optimizer_steps": 6,
                    "batch_size": 2,
                    "selection_metric": "eer",
                    "training_views": ["clean"],
                }
            },
        }
        eer_sequence = iter([
            (0.2, 0.9, {"eer": 0.05}),
            (0.4, 0.7, {"eer": 0.25}),
        ])
        out_arm = self.folder / "run-arm-best-eer"
        argv_arm = [
            "train",
            "--manifest", str(self.manifest),
            "--config", str(self.config),
            "--output", str(out_arm),
            "--device", "cpu",
            "--arm", "M1",
            "--best-eer",
            "--seed", "2209",
        ]
        with patch.object(train, "build_model", side_effect=lambda *_: self.plain_model_cls()), \
                patch.object(train, "experiment_settings", return_value=fake_protocol), \
                patch.object(train, "verify_initial_weights", return_value=None), \
                patch.object(train, "evaluate", side_effect=lambda *a, **k: next(eer_sequence)), \
                patch.object(sys, "argv", argv_arm):
            self.assertEqual(train.main(), 0)

        arm_metrics = json.loads((out_arm / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(arm_metrics["checkpoint_selection"], "best_dev_eer")
        self.assertEqual(arm_metrics["optimizer_steps"], 6)
        # Saved at epoch 1 (3 steps, eer=0.05), NOT epoch 2 (6 steps, eer=0.25)
        self.assertEqual(arm_metrics["checkpoint_optimizer_steps"], 3)
        self.assertAlmostEqual(arm_metrics["best_dev_eer"], 0.05)


if __name__ == "__main__":
    unittest.main()
