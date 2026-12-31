"""Unit tests for protocol v3 duration binning, audio normalization, and Parquet discovery."""

from __future__ import annotations

import importlib.util
import io
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

AUDIO_DEPS = ("numpy", "soundfile", "scipy")
PARQUET_DEPS = (*AUDIO_DEPS, "pyarrow")
HAS_AUDIO_DEPS = all(importlib.util.find_spec(name) is not None for name in AUDIO_DEPS)
HAS_PARQUET_DEPS = all(importlib.util.find_spec(name) is not None for name in PARQUET_DEPS)


def _wav_bytes(duration_s: float, sr: int = 16000) -> bytes:
    import numpy as np
    import soundfile as sf

    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float32) / sr
    samples = 0.2 * np.sin(2.0 * math.pi * 440.0 * t).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class ProtocolV3Tests(unittest.TestCase):
    @unittest.skipUnless(HAS_AUDIO_DEPS, "requires numpy, soundfile, and scipy")
    def test_duration_bin_boundaries(self) -> None:
        from prepare_turkish_protocol_v3 import duration_bin

        self.assertEqual(duration_bin(2.5), "2.5-3.0")
        self.assertEqual(duration_bin(2.999), "2.5-3.0")
        self.assertEqual(duration_bin(3.0), "3.0-3.5")
        self.assertEqual(duration_bin(7.5), "7.5-8.0")
        self.assertEqual(duration_bin(8.0), "7.5-8.0")

        for out_of_range in (-1.0, 0.0, 2.49, 8.001, 10.0):
            self.assertIsNone(duration_bin(out_of_range))

    @unittest.skipUnless(HAS_AUDIO_DEPS, "requires numpy, soundfile, and scipy")
    def test_normalize_audio_stereo_downmix(self) -> None:
        import numpy as np
        from prepare_turkish_protocol_v3 import TARGET_SR, normalize_audio

        t = np.arange(TARGET_SR, dtype=np.float32) / TARGET_SR
        wave = np.sin(2.0 * math.pi * 440.0 * t).astype(np.float32)
        stereo = np.stack([0.6 * wave, 0.2 * wave], axis=1)
        expected_mono, expected_dbfs = normalize_audio(0.4 * wave, TARGET_SR)

        norm, actual_dbfs = normalize_audio(stereo, TARGET_SR)
        self.assertEqual(norm.ndim, 1)
        self.assertEqual(norm.dtype, np.float32)
        self.assertEqual(len(norm), TARGET_SR)
        self.assertTrue(np.allclose(norm, expected_mono, atol=1e-5))
        self.assertAlmostEqual(actual_dbfs, expected_dbfs, places=2)

    @unittest.skipUnless(HAS_AUDIO_DEPS, "requires numpy, soundfile, and scipy")
    def test_normalize_audio_resampling(self) -> None:
        import numpy as np
        from prepare_turkish_protocol_v3 import TARGET_SR, normalize_audio

        for src_sr in (8000, 24000, 48000):
            t = np.arange(src_sr, dtype=np.float32) / src_sr
            wave = 0.25 * np.sin(2.0 * math.pi * 300.0 * t).astype(np.float32)
            norm, _ = normalize_audio(wave, src_sr)
            self.assertEqual(norm.ndim, 1)
            self.assertEqual(norm.dtype, np.float32)
            self.assertEqual(len(norm), TARGET_SR)

    @unittest.skipUnless(HAS_AUDIO_DEPS, "requires numpy, soundfile, and scipy")
    def test_normalize_audio_rms_target(self) -> None:
        import numpy as np
        from prepare_turkish_protocol_v3 import TARGET_RMS_DBFS, TARGET_SR, normalize_audio

        t = np.arange(TARGET_SR, dtype=np.float32) / TARGET_SR
        for amplitude in (0.02, 0.5):
            wave = amplitude * np.sin(2.0 * math.pi * 440.0 * t).astype(np.float32)
            norm, actual_dbfs = normalize_audio(wave, TARGET_SR)
            self.assertAlmostEqual(actual_dbfs, TARGET_RMS_DBFS, delta=0.05)
            measured_rms = float(np.sqrt(np.mean(np.square(norm))))
            self.assertAlmostEqual(measured_rms, 10.0 ** (TARGET_RMS_DBFS / 20.0), places=4)

    @unittest.skipUnless(HAS_AUDIO_DEPS, "requires numpy, soundfile, and scipy")
    def test_normalize_audio_peak_cap(self) -> None:
        import numpy as np
        from prepare_turkish_protocol_v3 import (
            PEAK_CAP_LINEAR,
            TARGET_RMS_DBFS,
            TARGET_SR,
            normalize_audio,
        )

        # Single-sample impulse has extreme crest factor, so -20 dBFS RMS scaling
        # exceeds 0 dBFS and must be attenuated to the -1 dBFS peak cap.
        impulse = np.zeros(TARGET_SR, dtype=np.float32)
        impulse[1000] = 1.0
        norm, actual_dbfs = normalize_audio(impulse, TARGET_SR)
        max_abs = float(np.max(np.abs(norm)))
        self.assertLessEqual(max_abs, PEAK_CAP_LINEAR + 1e-6)
        self.assertAlmostEqual(max_abs, PEAK_CAP_LINEAR, places=5)
        self.assertLess(actual_dbfs, TARGET_RMS_DBFS)

    @unittest.skipUnless(HAS_AUDIO_DEPS, "requires numpy, soundfile, and scipy")
    def test_normalize_audio_empty_raises(self) -> None:
        import numpy as np
        from prepare_turkish_protocol_v3 import TARGET_SR, normalize_audio

        with self.assertRaises(ValueError):
            normalize_audio(np.array([], dtype=np.float32), TARGET_SR)
        with self.assertRaises(ValueError):
            normalize_audio([], TARGET_SR)

    @unittest.skipUnless(HAS_PARQUET_DEPS, "requires numpy, soundfile, scipy, and pyarrow")
    def test_collect_synthetic_tts_parquet_recursive_discovery(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq
        from prepare_turkish_protocol_v3 import SYN_TTS, collect_synthetic_tts_parquet

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Empty directory returns an empty mapping.
            self.assertEqual(dict(collect_synthetic_tts_parquet(root, seed=2209)), {})

            nested_dir = root / "data"
            nested_dir.mkdir(parents=True)
            train_shard = nested_dir / "train-00000-of-00001.parquet"
            ignored_shard = nested_dir / "validation-00000-of-00001.parquet"

            train_table = pa.table(
                {
                    "audio": [
                        {"bytes": _wav_bytes(3.2), "path": "a.wav"},
                        {"bytes": _wav_bytes(5.1), "path": "b.wav"},
                        {"bytes": _wav_bytes(1.0), "path": "too_short.wav"},
                    ],
                    "speaker": ["spk_1", "spk_2", "spk_1"],
                    "source": ["news", "podcast", "news"],
                    "sample_rate": [16000, 16000, 16000],
                }
            )
            pq.write_table(train_table, train_shard)

            ignored_table = pa.table(
                {
                    "audio": [{"bytes": _wav_bytes(4.0), "path": "ignored.wav"}],
                    "speaker": ["spk_ignored"],
                    "source": ["other"],
                    "sample_rate": [16000],
                }
            )
            pq.write_table(ignored_table, ignored_shard)

            by_bin = collect_synthetic_tts_parquet(root, per_speaker_limit=10, seed=2209)
            self.assertEqual(sorted(by_bin.keys()), ["3.0-3.5", "5.0-5.5"])
            self.assertEqual(len(by_bin["3.0-3.5"]), 1)
            self.assertEqual(len(by_bin["5.0-5.5"]), 1)

            row = by_bin["3.0-3.5"][0]
            self.assertEqual(row["kind"], "parquet_bytes")
            self.assertEqual(row["source"], SYN_TTS)
            self.assertEqual(row["family"], "freya")
            self.assertEqual(row["label"], 0)
            self.assertEqual(row["split"], "train")
            self.assertEqual(row["groups"]["tts_speaker"], "spk_1")
            self.assertEqual(row["groups"]["domain"], "news")


if __name__ == "__main__":
    unittest.main()
