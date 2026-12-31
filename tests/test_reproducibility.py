"""Unit tests for portable run metadata and deterministic gzip output."""

from __future__ import annotations

import gzip
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from reproducibility import (  # noqa: E402
    build_run_summary,
    portable_path,
    sanitize_command,
    write_gzip_deterministic,
    write_run_summary,
)


class ReproducibilityTests(unittest.TestCase):
    def test_portable_path_avoids_absolute_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inside = root / "config" / "model.conf"
            inside.parent.mkdir(parents=True)
            inside.write_text("{}", encoding="utf-8")
            self.assertEqual(portable_path(inside, [root]), "config/model.conf")

            outside = root / "other" / "file.jsonl"
            outside.parent.mkdir(parents=True)
            outside.write_text("", encoding="utf-8")
            result = portable_path(outside, [root / "sub"])
            self.assertEqual(result, "file.jsonl")
            self.assertFalse(result.startswith("/"))

    def test_write_gzip_deterministic_matches_across_calls(self) -> None:
        payload = b'{"clip_id":"a","score":0.25}\n{"clip_id":"b","score":0.75}\n'
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "first.jsonl.gz"
            second = Path(tmp) / "second.jsonl.gz"
            digest_a = write_gzip_deterministic(first, payload)
            time.sleep(0.05)
            digest_b = write_gzip_deterministic(second, payload)
            self.assertEqual(digest_a, digest_b)
            self.assertEqual(gzip.decompress(first.read_bytes()), payload)
            self.assertEqual(gzip.decompress(second.read_bytes()), payload)

    def test_write_run_summary_records_required_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            config = base / "cfg.conf"
            manifest = base / "data.jsonl"
            checkpoint = base / "best.pth"
            for item, content in ((config, "{}"), (manifest, "{}\n"), (checkpoint, "pt")):
                item.write_text(content, encoding="utf-8")

            summary = build_run_summary(
                config_path=config,
                manifest_path=manifest,
                checkpoint_path=checkpoint,
                command=["python", "scripts/train_turkish.py", str(config)],
                device="cpu",
                seed=2209,
                arm="M1",
            )
            target = write_run_summary(base, summary)
            loaded = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(loaded["schema_version"], 1)
            self.assertEqual(loaded["seed"], 2209)
            self.assertEqual(loaded["arm"], "M1")
            self.assertIn("git", loaded)
            self.assertIn("packages", loaded)
            self.assertEqual(loaded["inputs"]["config"]["path"], "cfg.conf")
            self.assertEqual(loaded["inputs"]["manifest"]["path"], "data.jsonl")
            self.assertEqual(loaded["artifacts"]["checkpoint"]["path"], "best.pth")
            self.assertFalse(any(part.startswith("/") for part in loaded["command"]))

    def test_sanitize_command_strips_posix_windows_and_unc_paths(self) -> None:
        command = [
            "python",
            "scripts/train_turkish.py",
            "--config=/nonexistent/secret/dir/model.conf",
            "/nonexistent/secret/data/manifest.jsonl",
            r"C:\Users\alice\project\train.jsonl",
            r"--manifest=C:\Users\alice\project\dev.jsonl",
            "--checkpoint=D:/work/models/best.pth",
            r"\\host\share\datasets\eval.jsonl",
            r"--output=\\host\share\runs\summary.json",
            "--seed=2209",
            "--rel=dataset/v3.jsonl",
        ]
        sanitized = sanitize_command(command)
        self.assertEqual(
            sanitized,
            [
                "python",
                "scripts/train_turkish.py",
                "--config=model.conf",
                "manifest.jsonl",
                "train.jsonl",
                "--manifest=dev.jsonl",
                "--checkpoint=best.pth",
                "eval.jsonl",
                "--output=summary.json",
                "--seed=2209",
                "--rel=dataset/v3.jsonl",
            ],
        )


if __name__ == "__main__":
    unittest.main()
