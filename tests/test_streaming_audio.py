import importlib.util
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from streaming_audio import (
    AudioWindow,
    HOP_SAMPLES,
    RemoteAudioWindows,
    TorchWindowScorer,
    WINDOW_SAMPLES,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None


def pcm(sample, count):
    return struct.pack("<h", sample) * count


class StreamingTest(unittest.TestCase):
    def test_chunk_boundaries_and_one_second_hop(self):
        stream = RemoteAudioWindows()
        self.assertEqual(stream.feed_pcm16le(pcm(3000, 50000), 0), [])
        windows = stream.feed_pcm16le(pcm(3000, WINDOW_SAMPLES + HOP_SAMPLES - 50000), 50000)
        self.assertEqual([(w.start_sample, w.end_sample) for w in windows],
                         [(0, WINDOW_SAMPLES), (HOP_SAMPLES, WINDOW_SAMPLES + HOP_SAMPLES)])
        self.assertEqual(len(windows[0].pcm), WINDOW_SAMPLES)
        self.assertEqual(windows[0].pcm[0], 3000 / 32768)

    def test_silence_skips_inference_and_preserves_clock(self):
        stream = RemoteAudioWindows(vad=lambda frame: any(frame))
        self.assertEqual(stream.feed_pcm16le(pcm(0, WINDOW_SAMPLES), 0), [])
        windows = stream.feed_pcm16le(pcm(3000, HOP_SAMPLES), WINDOW_SAMPLES)
        self.assertEqual(windows[0].start_sample, HOP_SAMPLES)

    def test_discontinuity_does_not_merge_segments(self):
        stream = RemoteAudioWindows()
        self.assertEqual(stream.feed_pcm16le(pcm(1000, 40000), 0), [])
        self.assertEqual(stream.feed_pcm16le(pcm(1000, 40000), 40100), [])
        windows = stream.feed_pcm16le(pcm(1000, WINDOW_SAMPLES - 40000), 80100)
        self.assertEqual(windows[0].start_sample, 40100)
        with self.assertRaises(ValueError):
            stream.feed_pcm16le(b"x", stream.expected_sample)


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TorchWindowScorerTest(unittest.TestCase):
    @staticmethod
    def _dummy_model(logits_pair):
        import torch

        class DummyAASIST(torch.nn.Module):
            def __init__(self, pair):
                super().__init__()
                self.pair = pair

            def forward(self, audio):
                logits = torch.tensor(
                    [self.pair], dtype=torch.float32, device=audio.device
                )
                return None, logits

        return DummyAASIST(logits_pair)

    @staticmethod
    def _window(length=WINDOW_SAMPLES, start=0):
        return AudioWindow(start, start + length, (0.0,) * length)

    def test_threshold_validation(self):
        model = self._dummy_model([0.0, 0.0])
        for invalid in (float("nan"), float("inf"), float("-inf"), -0.1, 1.1):
            with self.subTest(threshold=invalid):
                with self.assertRaises(ValueError):
                    TorchWindowScorer(model, "cpu", invalid)
        # Boundary values 0.0 and 1.0 are valid.
        self.assertEqual(TorchWindowScorer(model, "cpu", 0.0).threshold, 0.0)
        self.assertEqual(TorchWindowScorer(model, "cpu", 1.0).threshold, 1.0)

    def test_wrong_sample_count_raises(self):
        scorer = TorchWindowScorer(self._dummy_model([0.0, 0.0]), "cpu", 0.5)
        for bad_len in (0, WINDOW_SAMPLES - 1, WINDOW_SAMPLES + 1):
            with self.subTest(length=bad_len):
                with self.assertRaises(ValueError):
                    scorer.score(self._window(length=bad_len))

    def test_non_finite_model_output_raises(self):
        window = self._window()
        for bad_logits in (
            [float("nan"), 0.0],
            [0.0, float("nan")],
            [float("inf"), float("inf")],
        ):
            with self.subTest(logits=bad_logits):
                scorer = TorchWindowScorer(self._dummy_model(bad_logits), "cpu", 0.5)
                with self.assertRaises(ValueError):
                    scorer.score(window)

    def test_flagged_boundary(self):
        window = self._window(start=HOP_SAMPLES)
        # Equal logits produce genuine_score == 0.5 exactly.
        equal_model = self._dummy_model([0.0, 0.0])

        at_boundary = TorchWindowScorer(equal_model, "cpu", 0.5).score(window)
        self.assertEqual(at_boundary["start_sample"], HOP_SAMPLES)
        self.assertEqual(at_boundary["end_sample"], HOP_SAMPLES + WINDOW_SAMPLES)
        self.assertEqual(at_boundary["genuine_score"], 0.5)
        self.assertFalse(at_boundary["flagged"])

        below_threshold = TorchWindowScorer(equal_model, "cpu", 0.5001).score(window)
        self.assertTrue(below_threshold["flagged"])

        spoof_like = TorchWindowScorer(self._dummy_model([2.0, 0.0]), "cpu", 0.5).score(window)
        self.assertLess(spoof_like["genuine_score"], 0.5)
        self.assertTrue(spoof_like["flagged"])

        genuine_like = TorchWindowScorer(self._dummy_model([0.0, 2.0]), "cpu", 0.5).score(window)
        self.assertGreater(genuine_like["genuine_score"], 0.5)
        self.assertFalse(genuine_like["flagged"])


if __name__ == "__main__":
    unittest.main()
