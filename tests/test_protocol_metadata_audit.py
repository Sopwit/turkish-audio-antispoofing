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


if __name__ == "__main__":
    unittest.main()
