"""Unit tests for protocol v5 Common Voice 28 full candidate filtering and schema compatibility."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from aasist_protocol import require_clean_development  # noqa: E402

DEPENDENCIES = ("numpy", "soundfile", "scipy")
HAS_AUDIO_DEPS = all(importlib.util.find_spec(name) for name in DEPENDENCIES)


def write_wav(path: Path, seconds: float = 3.0, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(b"\x00\x00" * int(seconds * sr))


class ProtocolV5Tests(unittest.TestCase):
    def test_require_clean_development_accepts_schema_5(self) -> None:
        rows = [
            {"schema_version": 5, "source": "commonvoice_28_tr_full", "channel": "clean"},
            {"schema_version": 5, "source": "Real-TurnTurk", "channel": None},
        ]
        require_clean_development(rows)

    @unittest.skipUnless(HAS_AUDIO_DEPS, "requires numpy, soundfile, and scipy")
    def test_collect_cv28_full_candidates_excludes_cross_split_speakers(self) -> None:
        from prepare_turkish_protocol_v5 import collect_cv28_full_candidates

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            wav_train_ok = base / "wav" / "train_ok.wav"
            wav_dev_ok = base / "wav" / "dev_ok.wav"
            wav_overlap_tr = base / "wav" / "overlap_tr.wav"
            wav_overlap_dev = base / "wav" / "overlap_dev.wav"
            for wav in (wav_train_ok, wav_dev_ok, wav_overlap_tr, wav_overlap_dev):
                write_wav(wav, seconds=3.2)

            manifest = base / "cv28_full.jsonl"
            records = [
                {"path": "wav/train_ok.wav", "split": "train", "label": 1, "speaker_id": "spk_a"},
                {"path": "wav/dev_ok.wav", "split": "validation", "label": 1, "speaker_id": "spk_b"},
                {"path": "wav/overlap_tr.wav", "split": "train", "label": 1, "speaker_id": "spk_x"},
                {"path": "wav/overlap_dev.wav", "split": "validation", "label": 1, "speaker_id": "spk_x"},
            ]
            manifest.write_text(
                "".join(json.dumps(r) + "\n" for r in records),
                encoding="utf-8",
            )

            real_bins, excluded = collect_cv28_full_candidates(manifest, max_cv_per_split=10, seed=2209)
            self.assertEqual(excluded, 1)
            train_ids = {
                item["speaker_roles"]["source"]["id"]
                for items in real_bins["train"].values()
                for item in items
            }
            dev_ids = {
                item["speaker_roles"]["source"]["id"]
                for items in real_bins["dev"].values()
                for item in items
            }
            self.assertEqual(train_ids, {"commonvoice_28:spk_a"})
            self.assertEqual(dev_ids, {"commonvoice_28:spk_b"})


if __name__ == "__main__":
    unittest.main()
