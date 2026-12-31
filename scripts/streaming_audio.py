"""Window a mono 16 kHz remote PCM stream and score it with PyTorch."""

from array import array
from dataclasses import dataclass
from math import isfinite
import sys
from typing import Callable


SAMPLE_RATE = 16_000
WINDOW_SAMPLES = 64_600
HOP_SAMPLES = 16_000
FRAME_SAMPLES = 320


def voiced_energy(frame):
    """Simple energy gate baseline, replaceable by a validated VAD callback."""
    if not frame:
        return 0.0
    return sum(sample * sample for sample in frame) / len(frame) >= 1e-5


@dataclass(frozen=True)
class AudioWindow:
    start_sample: int
    end_sample: int
    pcm: tuple[float, ...]


class RemoteAudioWindows:
    """Feed only the consented far-end track, decoded and resampled upstream."""

    def __init__(self, vad: Callable = voiced_energy, minimum_voiced=0.2):
        if not 0 < minimum_voiced <= 1:
            raise ValueError("minimum_voiced must be in (0, 1]")
        self.vad = vad
        self.minimum_voiced = minimum_voiced
        self.reset()

    def reset(self, start_sample=0):
        self.buffer = []
        self.start_sample = start_sample
        self.expected_sample = start_sample
        self._last_covered_end = start_sample

    def _passes_vad(self, candidate):
        voiced = 0
        for i in range(0, WINDOW_SAMPLES, FRAME_SAMPLES):
            frame = candidate[i:i + FRAME_SAMPLES]
            if self.vad(frame):
                voiced += len(frame)
        return voiced >= self.minimum_voiced * WINDOW_SAMPLES

    def feed_pcm16le(self, pcm, first_sample):
        """A gap resets the window; it never joins unrelated audio segments."""
        if len(pcm) % 2 or first_sample < 0:
            raise ValueError("Expected aligned signed 16-bit samples and a nonnegative offset")
        samples = array("h")
        samples.frombytes(pcm)
        if sys.byteorder != "little":
            samples.byteswap()
        if first_sample != self.expected_sample:
            self.reset(first_sample)
        self.expected_sample += len(samples)
        self.buffer.extend(value / 32768.0 for value in samples)
        windows = []
        while len(self.buffer) >= WINDOW_SAMPLES:
            end = self.start_sample + WINDOW_SAMPLES
            candidate = self.buffer[:WINDOW_SAMPLES]
            if self._passes_vad(candidate):
                windows.append(AudioWindow(self.start_sample, end, tuple(candidate)))
            self._last_covered_end = end
            del self.buffer[:HOP_SAMPLES]
            self.start_sample += HOP_SAMPLES
        return windows

    def flush(self, *, pad_short: bool = True):
        """Emit a final wrap-padded window for short clips or trailing remainders."""
        if not self.buffer or self.expected_sample <= self._last_covered_end:
            self.reset(self.expected_sample)
            return []
        if not pad_short:
            self.reset(self.expected_sample)
            return []
        n = len(self.buffer)
        repeats = (WINDOW_SAMPLES + n - 1) // n
        candidate = (self.buffer * repeats)[:WINDOW_SAMPLES]
        windows = []
        if self._passes_vad(candidate):
            windows.append(AudioWindow(self.start_sample, self.expected_sample, tuple(candidate)))
        self.reset(self.expected_sample)
        return windows


class TorchWindowScorer:
    """AASIST-L PyTorch scoring with an already-selected genuine-score threshold."""

    def __init__(
        self,
        model,
        device,
        threshold,
        temperature: float = 1.0,
        score_mode: str = "softmax",
    ):
        if score_mode not in ("softmax", "llr"):
            raise ValueError(f"Unsupported score_mode: {score_mode!r}; expected 'softmax' or 'llr'")
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not isfinite(threshold)
        ):
            raise ValueError("Expected a finite genuine-score threshold")
        if score_mode == "softmax" and not 0 <= threshold <= 1:
            raise ValueError("Expected a frozen genuine-score threshold in [0, 1]")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not isfinite(temperature)
            or temperature <= 0
        ):
            raise ValueError("Expected a finite positive temperature")
        self.model = model.to(device).eval()
        self.device = device
        self.threshold = float(threshold)
        self.temperature = float(temperature)
        self.score_mode = score_mode

    def _logits_to_scores(self, logits):
        import torch

        if self.score_mode == "llr":
            llr = (logits[:, 1] - logits[:, 0]) / self.temperature
            return llr, torch.sigmoid(llr)
        probs = torch.softmax(logits / self.temperature, dim=1)[:, 1]
        return probs, probs

    def _build_result(self, window, genuine_score: float, genuine_prob: float) -> dict:
        if not (isfinite(genuine_score) and isfinite(genuine_prob)):
            raise ValueError("AASIST-L produced a non-finite genuine score")
        return {
            "start_sample": window.start_sample,
            "end_sample": window.end_sample,
            "genuine_score": genuine_score,
            "genuine_prob": genuine_prob,
            "spoof_prob": float(1.0 - genuine_prob),
            "score_mode": self.score_mode,
            "flagged": genuine_score < self.threshold,
        }

    def score(self, window):
        import torch

        if len(window.pcm) != WINDOW_SAMPLES:
            raise ValueError("AASIST-L requires exactly 64600 samples")
        with torch.inference_mode():
            audio = torch.tensor(window.pcm, dtype=torch.float32, device=self.device).unsqueeze(0)
            _, logits = self.model(audio)
            scores_t, probs_t = self._logits_to_scores(logits)
            genuine = float(scores_t[0].item())
            genuine_prob = float(probs_t[0].item())
        return self._build_result(window, genuine, genuine_prob)

    def score_batch(self, windows, *, batch_size: int = 8):
        """Score a sequence of AudioWindow items in mini-batches."""
        import torch

        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        items = list(windows)
        if not items:
            return []
        for window in items:
            if len(window.pcm) != WINDOW_SAMPLES:
                raise ValueError("AASIST-L requires exactly 64600 samples")

        results = []
        with torch.inference_mode():
            for offset in range(0, len(items), batch_size):
                chunk = items[offset:offset + batch_size]
                audio = torch.tensor(
                    [window.pcm for window in chunk],
                    dtype=torch.float32,
                    device=self.device,
                )
                _, logits = self.model(audio)
                if logits.shape[0] != len(chunk):
                    raise ValueError(
                        f"Model returned {logits.shape[0]} rows for batch size {len(chunk)}"
                    )
                scores_t, probs_t = self._logits_to_scores(logits)
                scores = scores_t.detach().cpu().tolist()
                probs = probs_t.detach().cpu().tolist()
                for window, genuine, genuine_prob in zip(chunk, scores, probs):
                    results.append(self._build_result(window, float(genuine), float(genuine_prob)))
        return results
