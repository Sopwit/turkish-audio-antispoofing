"""Unit tests for reproducible single-manifest metadata shortcut auditing."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

DEPENDENCIES = ("numpy", "soundfile", "scipy", "sklearn")
HAS_AUDIT_DEPS = all(importlib.util.find_spec(name) for name in DEPENDENCIES)


def write_wav(path: Path, samples_count: int, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(b"\x00\x00" * samples_count)


def write_tone_with_silence_wav(
    path: Path,
    *,
    lead_silence_s: float,
    active_s: float,
    trail_silence_s: float,
    freq_hz: float = 440.0,
    sample_rate: int = 16000,
) -> None:
    import numpy as np
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    lead = np.zeros(int(round(lead_silence_s * sample_rate)), dtype=np.float64)
    n_active = int(round(active_s * sample_rate))
    t = np.arange(n_active, dtype=np.float64) / float(sample_rate)
    tone = 0.25 * np.sin(2.0 * np.pi * freq_hz * t) + 0.10 * np.sin(
        2.0 * np.pi * (3.0 * freq_hz) * t
    )
    fade = min(int(round(0.02 * sample_rate)), n_active // 4)
    if fade > 0:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float64)))
        tone[:fade] *= ramp
        tone[-fade:] *= ramp[::-1]
    trail = np.zeros(int(round(trail_silence_s * sample_rate)), dtype=np.float64)
    waveform = np.concatenate([lead, tone, trail])
    sf.write(str(path), waveform, sample_rate, subtype="PCM_16")


@unittest.skipUnless(HAS_AUDIT_DEPS, "requires numpy, soundfile, scipy, and scikit-learn")
class ProtocolMetadataAuditTests(unittest.TestCase):
    def test_cli_generates_required_fields_and_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            rows = []
            for split, count in (("train", 4), ("dev", 2), ("test", 2)):
                for i in range(count):
                    for label, source in ((0, "fake_src"), (1, "real_src")):
                        wav = base / "audio" / f"{split}_{label}_{i}.wav"
                        write_wav(wav, 16000 + i * 800)
                        rows.append({
                            "path": wav.relative_to(base).as_posix(),
                            "split": split,
                            "label": label,
                            "source": source,
                        })
            manifest = base / "protocol.jsonl"
            manifest.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            output = base / "audit.json"
            cmd = [
                sys.executable,
                str(SCRIPTS / "audit_protocol_metadata.py"),
                "--manifest",
                str(manifest),
                "--output",
                str(output),
            ]
            completed = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)

            payload = json.loads(output.read_text(encoding="utf-8"))
            for key in (
                "protocol",
                "scope",
                "manifest",
                "manifest_sha256",
                "train_count",
                "eval_counts",
                "balanced_accuracy",
                "shortcut_warning",
                "sci_01_status",
                "warning_note",
                "metadata_by_condition",
            ):
                self.assertIn(key, payload)
            self.assertNotIn("acoustic_probes", payload)
            self.assertNotIn("acoustic_shortcut_warning", payload)
            self.assertNotIn("top_acoustic_leaks", payload)
            self.assertEqual(payload["train_count"], 8)
            self.assertEqual(payload["eval_counts"], {"dev_clean": 4, "test_clean": 4})
            self.assertEqual(payload["balanced_accuracy"]["dev_clean"]["source_only"], 1.0)
            self.assertEqual(payload["balanced_accuracy"]["test_clean"]["source_only"], 1.0)
            self.assertTrue(payload["shortcut_warning"])
            self.assertEqual(payload["sci_01_status"], "OPEN")
            self.assertIn("KISAYOL UYARISI", payload["warning_note"])
            self.assertFalse(payload["manifest"].startswith("/"))

            overwrite = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(overwrite.returncode, 0)
            self.assertIn("new output file", overwrite.stderr)

    def test_cli_acoustic_detects_leading_silence_shortcut(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            rows = []
            for split, base_freq, count in (
                ("train", 300.0, 6),
                ("dev", 315.0, 4),
                ("test", 335.0, 4),
            ):
                for i in range(count):
                    freq_hz = base_freq + i * 60.0
                    # Identical metadata, duration, loudness, and spectrum across labels;
                    # only leading vs trailing silence placement differs by class.
                    for label, lead_s, trail_s in ((0, 0.4, 0.0), (1, 0.0, 0.4)):
                        wav = base / "audio" / f"{split}_{label}_{i}.wav"
                        write_tone_with_silence_wav(
                            wav,
                            lead_silence_s=lead_s,
                            active_s=1.0,
                            trail_silence_s=trail_s,
                            freq_hz=freq_hz,
                        )
                        rows.append({
                            "path": wav.relative_to(base).as_posix(),
                            "split": split,
                            "label": label,
                            "source": "shared_src",
                        })
            manifest = base / "protocol.jsonl"
            manifest.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            output = base / "audit_acoustic.json"
            cmd = [
                sys.executable,
                str(SCRIPTS / "audit_protocol_metadata.py"),
                "--manifest",
                str(manifest),
                "--output",
                str(output),
                "--acoustic",
            ]
            completed = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)

            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertFalse(payload["shortcut_warning"])
            self.assertEqual(payload["sci_01_status"], "METADATA_SHORTCUTS_OK")
            self.assertIn("acoustic_probes", payload)
            self.assertIn("acoustic_shortcut_warning", payload)
            self.assertIn("top_acoustic_leaks", payload)
            self.assertTrue(payload["acoustic_shortcut_warning"])

            expected_suites = (
                "silence_only",
                "loudness_snr_only",
                "spectral_bw_only",
                "all_acoustic_probes",
            )
            for split_key in ("dev_clean", "test_clean"):
                split_probes = payload["acoustic_probes"][split_key]
                for suite in expected_suites:
                    self.assertIn(suite, split_probes)
                    self.assertIn("decision_tree", split_probes[suite])
                    self.assertIn("logistic_regression", split_probes[suite])
                    self.assertIn("max", split_probes[suite])
                self.assertEqual(split_probes["silence_only"]["decision_tree"], 1.0)
                self.assertEqual(split_probes["silence_only"]["logistic_regression"], 1.0)
                self.assertEqual(split_probes["all_acoustic_probes"]["decision_tree"], 1.0)
                self.assertEqual(split_probes["all_acoustic_probes"]["logistic_regression"], 1.0)
                self.assertLessEqual(split_probes["loudness_snr_only"]["max"], 0.60)
                self.assertLessEqual(split_probes["spectral_bw_only"]["max"], 0.65)

            top_leaks = payload["top_acoustic_leaks"]
            self.assertGreaterEqual(len(top_leaks), 1)
            scores = [item["max_balanced_accuracy"] for item in top_leaks]
            self.assertEqual(scores, sorted(scores, reverse=True))
            top_by_name = {item["feature"]: item for item in top_leaks}
            self.assertIn("lead_sil_s", top_by_name)
            self.assertEqual(top_by_name["lead_sil_s"]["max_balanced_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
