"""Unit tests for Protocol v6 core, declarative specs, and Telephony v3 codec pipeline."""

from __future__ import annotations

import importlib.util
import io
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from aasist_protocol import require_clean_development  # noqa: E402
from create_real_codec_manifest import (  # noqa: E402
    CODEC_CONFIG,
    CODEC_CONFIG_V3,
    apply_gilbert_elliott_loss,
    codec_arguments,
)
from protocol_core import (  # noqa: E402
    add_comfort_noise,
    collect_synthetic_tts_parquet_stratified,
    duration_bin,
    lowpass_7k,
    normalize_audio,
    repartition_cv_speakers,
    select_speaker_capped_balanced,
    session_audit,
    speaker_concentration_metrics,
    trim_silence,
)

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_AUDIO_DEPS = all(
    importlib.util.find_spec(name) is not None for name in ("numpy", "scipy", "soundfile")
)
HAS_PARQUET_DEPS = HAS_AUDIO_DEPS and importlib.util.find_spec("pyarrow") is not None

PROTOCOL_V6_CONFIG = SCRIPTS / "config" / "protocol-v6.json"
TELEPHONY_V3_CONFIG = SCRIPTS / "config" / "telephone-codecs-v3.json"


def _write_tone_wav(path: Path, seconds: float = 3.2, sr: int = 16000, freq_hz: float = 440.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = int(round(seconds * sr))
    frames = bytearray()
    for i in range(n_samples):
        val = int(round(0.25 * 32767.0 * math.sin(2.0 * math.pi * freq_hz * i / sr)))
        frames.extend(struct.pack("<h", val))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(bytes(frames))


def _wav_bytes(seconds: float = 3.2, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    n_samples = int(round(seconds * sr))
    with wave.open(buf, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(struct.pack("<hh", 1200, -1200) * (n_samples // 2))
    return buf.getvalue()


class PurePythonProtocolV6Tests(unittest.TestCase):
    def test_require_clean_development_generalized_schema_version(self) -> None:
        for version in (2, 3, 4, 5, 6, 7, 42):
            require_clean_development([
                {"schema_version": version, "source": "commonvoice_28_tr_full", "channel": "clean"},
                {"schema_version": version, "source": "MLAAD", "channel": None},
            ])

        for bad_version in (1, 0, -1, None, True, False, "6", 2.5):
            with self.assertRaisesRegex(ValueError, "clean V2"):
                require_clean_development([
                    {"schema_version": bad_version, "source": "commonvoice_28_tr_full", "channel": "clean"}
                ])

        with self.assertRaisesRegex(ValueError, "clean V2"):
            require_clean_development([
                {"schema_version": 6, "source": "FLEURS_TR", "channel": "clean"}
            ])
        with self.assertRaisesRegex(ValueError, "clean V2"):
            require_clean_development([
                {"schema_version": 6, "source": "commonvoice_28_tr_full", "channel": "real_pstn_g711_alaw"}
            ])

    def test_duration_bin_boundaries(self) -> None:
        self.assertIsNone(duration_bin(2.49))
        self.assertEqual(duration_bin(2.5), "2.5-3.0")
        self.assertEqual(duration_bin(2.999), "2.5-3.0")
        self.assertEqual(duration_bin(3.0), "3.0-3.5")
        self.assertEqual(duration_bin(8.0), "7.5-8.0")
        self.assertIsNone(duration_bin(8.01))

    def test_repartition_cv_speakers_zero_overlap_and_stratified(self) -> None:
        rows = []
        # 60 speakers with varying clip counts (heavy, medium, light)
        for spk_idx in range(60):
            clip_count = 40 if spk_idx < 10 else (8 if spk_idx < 30 else 1)
            for clip_idx in range(clip_count):
                rows.append({
                    "path": f"clips/spk_{spk_idx:03d}_{clip_idx:03d}.wav",
                    "split": "train",
                    "label": 1,
                    "speaker_id": f"spk_{spk_idx:03d}",
                })

        repart_a = repartition_cv_speakers(rows, seed=2209, train_ratio=0.60, dev_ratio=0.15)
        repart_b = repartition_cv_speakers(rows, seed=2209, train_ratio=0.60, dev_ratio=0.15)
        self.assertEqual(repart_a, repart_b)
        self.assertEqual(len(repart_a), len(rows))

        spk_by_split = {
            sp: {r["speaker_id"] for r in repart_a if r["split"] == sp}
            for sp in ("train", "dev", "test")
        }
        self.assertEqual(spk_by_split["train"] & spk_by_split["dev"], set())
        self.assertEqual(spk_by_split["train"] & spk_by_split["test"], set())
        self.assertEqual(spk_by_split["dev"] & spk_by_split["test"], set())

        # Check approximate ratios across 60 speakers (36 / 9 / 15)
        self.assertEqual(len(spk_by_split["train"]), 36)
        self.assertEqual(len(spk_by_split["dev"]), 9)
        self.assertEqual(len(spk_by_split["test"]), 15)

        # Heavy speakers (spk_000..spk_009) should be represented in all 3 splits
        heavy = {f"spk_{i:03d}" for i in range(10)}
        for sp in ("train", "dev", "test"):
            self.assertGreaterEqual(len(spk_by_split[sp] & heavy), 1)

    def test_select_speaker_capped_balanced_enforces_cap_and_bin_match(self) -> None:
        cv_pool = []
        # 1 dominant speaker with 30 clips + 9 speakers with 3 clips each across 3 bins
        bins = ("2.5-3.0", "3.0-3.5", "3.5-4.0")
        for i in range(30):
            cv_pool.append({
                "clip_id": f"dom_{i}",
                "label": 1,
                "duration_bin": bins[i % 3],
                "speaker_roles": {"source": {"id": "commonvoice_28:dominant"}},
            })
        for spk in range(9):
            for b in bins:
                cv_pool.append({
                    "clip_id": f"s{spk}_{b}",
                    "label": 1,
                    "duration_bin": b,
                    "speaker_roles": {"source": {"id": f"commonvoice_28:spk_{spk}"}},
                })

        synth_pool = []
        for b in bins:
            for j in range(12):
                synth_pool.append({
                    "clip_id": f"syn_{b}_{j}",
                    "label": 0,
                    "duration_bin": b,
                    "family": "freya" if j % 2 == 0 else "xtts",
                    "source": "Synthetic_Turkish_TTS_Data" if j % 2 == 0 else "MLAAD",
                })

        chosen = select_speaker_capped_balanced(cv_pool, synth_pool, per_speaker_cap=3, seed=2209)
        real = [r for r in chosen if r["label"] == 1]
        fake = [r for r in chosen if r["label"] == 0]

        # Exact 1:1 count per duration bin
        self.assertEqual(
            Counter(r["duration_bin"] for r in real),
            Counter(r["duration_bin"] for r in fake),
        )
        # Global speaker cap <= 3 respected across all bins
        spk_counts = Counter(r["speaker_roles"]["source"]["id"] for r in real)
        self.assertTrue(all(cnt <= 3 for cnt in spk_counts.values()))
        # Dominant speaker capped at 3 and all 10 speakers utilized evenly
        self.assertEqual(spk_counts["commonvoice_28:dominant"], 3)
        self.assertEqual(len(spk_counts), 10)
        # Determinism check
        chosen2 = select_speaker_capped_balanced(cv_pool, synth_pool, per_speaker_cap=3, seed=2209)
        self.assertEqual([r["clip_id"] for r in chosen], [r["clip_id"] for r in chosen2])

    def test_speaker_concentration_metrics(self) -> None:
        self.assertEqual(
            speaker_concentration_metrics([]),
            {
                "unique_speakers": 0,
                "top3_share": 0.0,
                "top10_share": 0.0,
                "effective_speaker_count": 0.0,
            },
        )
        uniform_rows = [
            {"speaker_roles": {"source": {"id": f"spk_{i}"}}}
            for i in range(4)
            for _ in range(10)
        ]
        m_unif = speaker_concentration_metrics(uniform_rows)
        self.assertEqual(m_unif["unique_speakers"], 4)
        self.assertAlmostEqual(m_unif["top3_share"], 0.75, places=6)
        self.assertAlmostEqual(m_unif["top10_share"], 1.0, places=6)
        self.assertAlmostEqual(m_unif["effective_speaker_count"], 4.0, places=6)

        skewed_rows = (
            [{"speaker_id": "heavy"}] * 90
            + [{"speaker_id": f"light_{i}"} for i in range(10)]
        )
        m_skew = speaker_concentration_metrics(skewed_rows)
        self.assertEqual(m_skew["unique_speakers"], 11)
        self.assertAlmostEqual(m_skew["top3_share"], 0.92, places=6)
        self.assertAlmostEqual(m_skew["top10_share"], 0.99, places=6)
        self.assertLess(m_skew["effective_speaker_count"], 2.0)

    def test_session_audit_detects_session_and_speaker_overlaps(self) -> None:
        clean_rows = [
            {
                "split": "train",
                "groups": {"session": "sess_1"},
                "speaker_roles": {"source": {"id": "spk_1"}},
            },
            {
                "split": "dev",
                "groups": {"session": "sess_2"},
                "speaker_roles": {"source": {"id": "spk_2"}},
            },
            {
                "split": "test",
                "groups": {"session": "sess_3"},
                "speaker_roles": {"source": {"id": "spk_3"}},
            },
        ]
        ok = session_audit(clean_rows)
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["session_overlap_count"], 0)
        self.assertEqual(ok["speaker_overlap_count"], 0)

        bad_session = clean_rows + [
            {
                "split": "test",
                "groups": {"session": "sess_1"},
                "speaker_roles": {"source": {"id": "spk_4"}},
            }
        ]
        res_sess = session_audit(bad_session)
        self.assertFalse(res_sess["passed"])
        self.assertFalse(res_sess["session_disjoint"])
        self.assertEqual(res_sess["overlapping_sessions"], ["sess_1"])

        bad_speaker = clean_rows + [
            {
                "split": "dev",
                "groups": {"session": "sess_4"},
                "speaker_roles": {"source": {"id": "spk_1"}},
            }
        ]
        res_spk = session_audit(bad_speaker)
        self.assertFalse(res_spk["passed"])
        self.assertFalse(res_spk["speaker_disjoint"])
        self.assertEqual(res_spk["overlapping_speakers"], ["spk_1"])

    def test_protocol_v6_config_validity(self) -> None:
        cfg = json.loads(PROTOCOL_V6_CONFIG.read_text(encoding="utf-8"))
        self.assertEqual(cfg["schema_version"], 6)
        self.assertEqual(cfg["protocol_id"], "turkish_protocol_v6")

        repart = cfg["real_sources"]["development"]["repartition"]
        self.assertTrue(repart["enabled"])
        self.assertEqual(repart["expected_total_speakers"], 1704)
        self.assertAlmostEqual(
            repart["train_ratio"] + repart["dev_ratio"] + repart["test_ratio"], 1.0, places=6
        )

        # Real-TurnTurk held 100% external
        self.assertIn("Real-TurnTurk", cfg["real_sources"]["external_holdout"])
        self.assertIn("Real-TurnTurk", cfg["real_sources"]["excluded_from_development"])

        # Synthetic_Turkish_TTS_Data included in train with family "freya"
        parquet_tts = cfg["synthetic_sources"]["parquet_tts"]
        self.assertEqual(parquet_tts["source"], "Synthetic_Turkish_TTS_Data")
        self.assertEqual(parquet_tts["family"], "freya")
        self.assertEqual(parquet_tts["split"], "train")

        # Preprocessing parameters
        prep = cfg["preprocessing"]
        self.assertEqual(prep["sample_rate"], 16000)
        self.assertEqual(prep["rms_target_dbfs"], -20.0)
        self.assertEqual(prep["peak_cap_dbfs"], -1.0)
        self.assertTrue(prep["vad_trim"]["enabled"])
        self.assertTrue(prep["comfort_noise"]["enabled"])
        self.assertTrue(prep["lowpass_7k"]["enabled"])
        self.assertEqual(prep["lowpass_7k"]["cutoff_hz"], 7200.0)

        # Duration grid
        grid = cfg["duration_grid"]
        self.assertEqual(grid["min_dur"], 2.5)
        self.assertEqual(grid["max_dur"], 8.0)
        self.assertEqual(grid["bin_width"], 0.5)

    def test_telephone_codecs_v3_config_and_pre_filters(self) -> None:
        self.assertEqual(TELEPHONY_V3_CONFIG, CODEC_CONFIG_V3)
        cfg = json.loads(TELEPHONY_V3_CONFIG.read_text(encoding="utf-8"))
        self.assertEqual(cfg["version"], "telephone-codecs-v3")
        self.assertEqual(
            cfg["pcm"],
            {"sample_rate_hz": 16000, "channels": 1, "codec": "pcm_s16le"},
        )

        expected_profiles = {
            "pstn_g711_alaw",
            "pstn_g711_mulaw",
            "voip_opus_nb_6k",
            "voip_opus_wb_16k",
            "voip_opus_swb_32k",
            "sip_g722_wb_64k",
            "dect_g726_32k",
            "ilbc_at",
        }
        self.assertEqual(set(cfg["encoders"].keys()), expected_profiles)

        alaw_opts = codec_arguments(cfg["encoders"]["pstn_g711_alaw"])
        alaw_map = dict(zip(alaw_opts[::2], alaw_opts[1::2]))
        self.assertEqual(alaw_map["-af"], "highpass=f=300:p=2,lowpass=f=3400:p=2")
        self.assertEqual(alaw_map["-c:a"], "pcm_alaw")

        # Backward compatibility with telephone-codecs-v2.json (no -af emitted)
        v2_cfg = json.loads(CODEC_CONFIG.read_text(encoding="utf-8"))
        v2_opts = codec_arguments(v2_cfg["encoders"]["g711_mulaw"])
        self.assertNotIn("-af", v2_opts)


class AudioSignalProtocolV6Tests(unittest.TestCase):
    @unittest.skipUnless(HAS_AUDIO_DEPS, "requires numpy, scipy, and soundfile")
    def test_trim_silence_trims_and_adds_deterministic_symmetric_margin(self) -> None:
        import numpy as np

        sr = 16000
        t = np.arange(sr, dtype=np.float32) / sr
        speech = 0.25 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
        padded = np.concatenate([
            np.zeros(sr, dtype=np.float32),
            speech,
            np.zeros(sr, dtype=np.float32),
        ])

        trimmed_a = trim_silence(padded, sr, top_db=30.0, margin_s_range=(0.05, 0.10), rng_seed=42)
        trimmed_b = trim_silence(padded, sr, top_db=30.0, margin_s_range=(0.05, 0.10), rng_seed=42)
        np.testing.assert_array_equal(trimmed_a, trimmed_b)
        self.assertLess(len(trimmed_a), int(1.3 * sr))
        self.assertGreater(len(trimmed_a), int(1.05 * sr))

        # No-silence clip receives symmetric padded margins on both ends
        no_sil_trimmed = trim_silence(speech, sr, top_db=30.0, margin_s_range=(0.05, 0.05), rng_seed=1)
        self.assertAlmostEqual(len(no_sil_trimmed) / sr, 1.10, delta=0.02)

        with self.assertRaises(ValueError):
            trim_silence(np.array([], dtype=np.float32), sr)

    @unittest.skipUnless(HAS_AUDIO_DEPS, "requires numpy, scipy, and soundfile")
    def test_add_comfort_noise_eliminates_digital_zeros(self) -> None:
        import numpy as np

        zeros = np.zeros(16000, dtype=np.float32)
        noisy_a = add_comfort_noise(zeros, noise_dbfs_range=(-55.0, -45.0), rng_seed=7)
        noisy_b = add_comfort_noise(zeros, noise_dbfs_range=(-55.0, -45.0), rng_seed=7)
        np.testing.assert_array_equal(noisy_a, noisy_b)

        zero_ratio = float(np.mean(noisy_a == 0.0))
        self.assertEqual(zero_ratio, 0.0)

        rms_dbfs = 20.0 * math.log10(float(np.sqrt(np.mean(noisy_a.astype(np.float64) ** 2))))
        self.assertGreaterEqual(rms_dbfs, -55.5)
        self.assertLessEqual(rms_dbfs, -44.5)

    @unittest.skipUnless(HAS_AUDIO_DEPS, "requires numpy, scipy, and soundfile")
    def test_lowpass_7k_attenuates_above_cutoff_and_preserves_passband(self) -> None:
        import numpy as np

        sr = 16000
        t = np.arange(sr, dtype=np.float32) / sr
        low_tone = 0.2 * np.sin(2.0 * np.pi * 1000.0 * t).astype(np.float32)
        high_tone = 0.2 * np.sin(2.0 * np.pi * 7700.0 * t).astype(np.float32)

        low_out = lowpass_7k(low_tone, sr, cutoff_hz=7200.0, order=6)
        high_out = lowpass_7k(high_tone, sr, cutoff_hz=7200.0, order=6)

        low_rms_ratio = float(np.sqrt(np.mean(low_out ** 2)) / np.sqrt(np.mean(low_tone ** 2)))
        high_rms_ratio = float(np.sqrt(np.mean(high_out ** 2)) / np.sqrt(np.mean(high_tone ** 2)))

        self.assertGreater(low_rms_ratio, 0.98)
        self.assertLess(high_rms_ratio, 0.10)

    @unittest.skipUnless(HAS_AUDIO_DEPS, "requires numpy, scipy, and soundfile")
    def test_normalize_audio_resamples_downmixes_and_rejects_empty(self) -> None:
        import numpy as np

        with self.assertRaises(ValueError):
            normalize_audio(np.array([], dtype=np.float32), 16000)

        sr_in = 8000
        t = np.arange(sr_in, dtype=np.float32) / sr_in
        mono = 0.05 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
        stereo = np.stack([mono, mono], axis=1)

        out, rms_dbfs = normalize_audio(stereo, sr_in, target_sr=16000, target_rms_dbfs=-20.0, peak_cap_dbfs=-1.0)
        self.assertEqual(out.ndim, 1)
        self.assertEqual(len(out), 16000)
        self.assertAlmostEqual(rms_dbfs, -20.0, delta=0.2)
        self.assertLessEqual(float(np.max(np.abs(out))), 10.0 ** (-1.0 / 20.0) + 1e-4)

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_apply_gilbert_elliott_loss_deterministic_and_bursty(self) -> None:
        import numpy as np

        sr = 16000
        # 20 seconds = 1000 frames of 20 ms
        audio = np.ones(sr * 20, dtype=np.float32) * 0.5

        zero_loss = apply_gilbert_elliott_loss(audio, sr, loss_rate=0.0, seed=123)
        np.testing.assert_array_equal(zero_loss, audio)

        full_loss = apply_gilbert_elliott_loss(audio, sr, loss_rate=1.0, seed=123)
        self.assertEqual(float(np.max(np.abs(full_loss))), 0.0)

        lost_a = apply_gilbert_elliott_loss(audio, sr, loss_rate=0.10, mean_burst=2.5, frame_ms=20.0, seed=42)
        lost_b = apply_gilbert_elliott_loss(audio, sr, loss_rate=0.10, mean_burst=2.5, frame_ms=20.0, seed=42)
        np.testing.assert_array_equal(lost_a, lost_b)

        frame_samples = int(round(sr * 0.020))
        frame_lost = [bool(np.all(lost_a[i * frame_samples:(i + 1) * frame_samples] == 0.0)) for i in range(1000)]
        observed_rate = sum(frame_lost) / len(frame_lost)
        self.assertGreater(observed_rate, 0.04)
        self.assertLess(observed_rate, 0.20)

        # Verify burstiness (average consecutive run length > 1.2)
        bursts = []
        run = 0
        for dropped in frame_lost:
            if dropped:
                run += 1
            elif run > 0:
                bursts.append(run)
                run = 0
        if run > 0:
            bursts.append(run)
        self.assertGreater(len(bursts), 0)
        self.assertGreater(sum(bursts) / len(bursts), 1.2)

    @unittest.skipUnless(HAS_PARQUET_DEPS, "requires numpy, scipy, soundfile, and pyarrow")
    def test_collect_synthetic_tts_parquet_stratified_multi_shard_row_groups(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        wav_payload = _wav_bytes(seconds=3.2, sr=16000)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for shard_idx in range(2):
                shard_path = root / f"train-{shard_idx:05d}-of-00002.parquet"
                rows = []
                for dom_idx in range(2):
                    for row_idx in range(4):
                        rows.append({
                            "audio": {"bytes": wav_payload},
                            "speaker": f"spk_{row_idx % 2}",
                            "source": f"domain_{shard_idx}_{dom_idx}",
                            "sample_rate": 16000,
                        })
                table = pa.Table.from_pylist(rows)
                pq.write_table(table, shard_path, row_group_size=2)

            by_bin = collect_synthetic_tts_parquet_stratified(
                root, per_speaker_limit=4, min_dur=2.5, max_dur=8.0, seed=2209
            )
            items = [item for lst in by_bin.values() for item in lst]
            self.assertEqual(len(items), 8)  # 2 speakers * 4 clips each
            spk_counts = Counter(item["groups"]["tts_speaker"] for item in items)
            self.assertEqual(spk_counts, Counter({"spk_0": 4, "spk_1": 4}))
            # Stratified across domains from BOTH shards
            domains = {item["groups"]["domain"] for item in items}
            self.assertEqual(domains, {"domain_0_0", "domain_0_1", "domain_1_0", "domain_1_1"})
            self.assertTrue(all(item["family"] == "freya" and item["split"] == "train" for item in items))

    @unittest.skipUnless(HAS_AUDIO_DEPS and shutil.which("ffmpeg"), "requires audio deps and FFmpeg")
    def test_v3_codec_roundtrip_16khz_mono(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src = base / "in.wav"
            _write_tone_wav(src, seconds=0.5, sr=16000)
            manifest = base / "in.jsonl"
            manifest.write_text(json.dumps({"path": "in.wav", "label": 1, "split": "test"}) + "\n")
            out_dir = base / "alaw_out"
            out_manifest = base / "alaw.jsonl"
            cmd = [
                sys.executable,
                str(SCRIPTS / "create_real_codec_manifest.py"),
                "--codec-config", str(TELEPHONY_V3_CONFIG),
                "--input-manifest", str(manifest),
                "--output-manifest", str(out_manifest),
                "--output-dir", str(out_dir),
                "--codec", "pstn_g711_alaw",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            with wave.open(str(out_dir / "00000000.wav"), "rb") as handle:
                self.assertEqual((handle.getframerate(), handle.getnchannels(), handle.getsampwidth()), (16000, 1, 2))
            log = json.loads(out_manifest.with_suffix(".codec-log.json").read_text(encoding="utf-8"))
            self.assertEqual(log["protocol"], "telephone-codecs-v3")
            self.assertIn("-af", log["encoder_arguments"])

    @unittest.skipUnless(HAS_AUDIO_DEPS, "requires numpy, scipy, and soundfile")
    def test_prepare_protocol_v6_cli_end_to_end_and_no_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cv_rows = []
            for spk_idx in range(12):
                wav = base / "cv" / f"spk_{spk_idx:02d}.wav"
                _write_tone_wav(wav, seconds=3.2, sr=16000)
                cv_rows.append({
                    "path": f"cv/spk_{spk_idx:02d}.wav",
                    "split": "train",
                    "label": 1,
                    "speaker_id": f"spk_{spk_idx:02d}",
                })
            cv_manifest = base / "cv28.jsonl"
            cv_manifest.write_text("".join(json.dumps(r) + "\n" for r in cv_rows), encoding="utf-8")

            inv_rows = []
            for idx, (gen, split_tag) in enumerate([
                ("MLAAD/tts_models_multilingual_multi-dataset_xtts_v2", "train"),
                ("MLAAD/tts_models_multilingual_multi-dataset_bark", "dev"),
                ("MLAAD/OmniVoice", "test"),
            ]):
                for k in range(2):
                    wav = base / "syn" / f"{split_tag}_{idx}_{k}.wav"
                    _write_tone_wav(wav, seconds=3.2, sr=16000)
                    inv_rows.append({
                        "path": f"syn/{split_tag}_{idx}_{k}.wav",
                        "clip_id": f"syn_{split_tag}_{idx}_{k}",
                        "source": "MLAAD",
                        "generator": gen,
                        "label": 0,
                    })
            inv_manifest = base / "inventory_v2.jsonl"
            inv_manifest.write_text("".join(json.dumps(r) + "\n" for r in inv_rows), encoding="utf-8")

            out_audio = base / "v6_audio"
            out_manifest = base / "turkish_protocol_v6.jsonl"
            out_report = base / "manifest_validation_v6.json"

            cmd = [
                sys.executable,
                str(SCRIPTS / "prepare_turkish_protocol_v6.py"),
                "--config", str(PROTOCOL_V6_CONFIG),
                "--cv28-manifest", str(cv_manifest),
                "--inventory-v2", str(inv_manifest),
                "--audio-dir", str(out_audio),
                "--manifest", str(out_manifest),
                "--report", str(out_report),
                "--seed", "2209",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)

            rows = [json.loads(line) for line in out_manifest.read_text(encoding="utf-8").splitlines() if line]
            self.assertGreaterEqual(len(rows), 6)
            require_clean_development(rows)
            self.assertTrue(all(r["schema_version"] == 6 for r in rows))
            self.assertTrue(all(r["source"] != "Real-TurnTurk" for r in rows))
            self.assertTrue(all(r["source"] != "FLEURS_TR" for r in rows))

            report = json.loads(out_report.read_text(encoding="utf-8"))
            self.assertEqual(report["schema_version"], 6)
            self.assertTrue(report["session_audit"]["passed"])
            self.assertFalse(report["real_turnturk_included"])
            self.assertFalse(report["fleurs_included"])

            # Must refuse to overwrite existing outputs
            res_again = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(res_again.returncode, 0)


if __name__ == "__main__":
    unittest.main()
