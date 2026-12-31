"""Regression tests for Common Voice official archive TSV parsing."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

DEPENDENCIES = ("numpy", "soundfile")
HAS_AUDIO_DEPS = all(importlib.util.find_spec(name) for name in DEPENDENCIES)


def write_wav(path: Path, seconds: float = 0.2, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(b"\x00\x00" * int(seconds * sr))


@unittest.skipUnless(HAS_AUDIO_DEPS, "requires numpy and soundfile")
class DownloadCommonVoiceTests(unittest.TestCase):
    def test_export_official_archive_preserves_rows_with_unescaped_quotes(self) -> None:
        from download_commonvoice_tr import export_official_archive

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = base / "cv_archive"
            clips = source / "clips"
            for name in ("clip_1.wav", "clip_2.wav", "clip_3.wav", "clip_4.wav"):
                write_wav(clips / name)

            header = "client_id\tpath\tsentence_id\tsentence\n"
            # Unescaped double quotes across consecutive rows would merge rows under QUOTE_MINIMAL.
            (source / "train.tsv").write_text(
                header
                + 'spk1\tclip_1.wav\ts1\t"Merhaba dünya dedi.\n'
                + 'spk2\tclip_2.wav\ts2\tİkinci cümle normal.\n'
                + 'spk3\tclip_3.wav\ts3\tÜçüncü cümlede "tırnak var.\n',
                encoding="utf-8",
            )
            (source / "dev.tsv").write_text(
                header + 'spk4\tclip_4.wav\ts4\t"Tek satırda tırnak.\n',
                encoding="utf-8",
            )
            (source / "test.tsv").write_text(header, encoding="utf-8")

            output = base / "commonvoice_test_fixed"
            manifest = base / "manifest.jsonl"
            provenance = base / "provenance.jsonl"
            args = argparse.Namespace(
                source_dir=source,
                output=output,
                manifest=manifest,
                provenance=provenance,
                all=True,
                limit=0,
                require_speaker_id=True,
            )

            rc = export_official_archive(args)
            self.assertEqual(rc, 0)

            rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line]
            prov = [json.loads(line) for line in provenance.read_text(encoding="utf-8").splitlines() if line]
            self.assertEqual(len(rows), 4)
            self.assertEqual(len(prov), 4)
            self.assertEqual([r["source_clip"] for r in prov], ["clip_1.wav", "clip_2.wav", "clip_3.wav", "clip_4.wav"])
            self.assertEqual([r["speaker_id"] for r in rows], ["spk1", "spk2", "spk3", "spk4"])
            self.assertEqual([r["split"] for r in rows], ["train", "train", "train", "validation"])


if __name__ == "__main__":
    unittest.main()
