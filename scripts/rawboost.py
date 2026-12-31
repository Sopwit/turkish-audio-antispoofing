"""Pure NumPy/SciPy RawBoost and telephone-channel audio augmentations.

Implements deterministic, dependency-free waveform augmentations for
anti-spoofing training:
  - RawBoost algorithms 1-5 (Tak et al., ICASSP 2022):
      1: LnL (linear and non-linear convolutive noise)
      2: ISD (impulsive signal-dependent additive noise)
      3: SSI (stationary signal-independent colored additive noise)
      4: Series combination (1 -> 2 -> 3)
      5: Series combination (1 -> 2)
  - Random gain jitter
  - ITU-T G.711 mu-law and A-law 8-bit companding roundtrips
  - Random Butterworth telephone bandpass filtering
  - Random frame-level packet loss (erasure)
  - Composable channel augmentation chain
"""

from __future__ import annotations

import numpy as np
from scipy import signal


def _ensure_rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    if rng is None:
        return np.random.default_rng()
    if isinstance(rng, np.random.Generator):
        return rng
    if isinstance(rng, (int, np.integer)) and not isinstance(rng, bool):
        return np.random.default_rng(int(rng))
    raise TypeError(f"rng must be a numpy.random.Generator, int, or None; got {type(rng).__name__}")


def _as_1d_float64(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D audio waveform, got shape {arr.shape}")
    return arr


def _norm_wav(x: np.ndarray, *, always: bool = False) -> np.ndarray:
    if x.size == 0:
        return x
    peak = float(np.max(np.abs(x)))
    if not np.isfinite(peak) or peak == 0.0:
        return np.zeros_like(x)
    if always or peak > 1.0:
        return x / peak
    return x


def _filter_fir(x: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x.copy()
    if coeffs.size <= 1:
        return x * (float(coeffs[0]) if coeffs.size == 1 else 1.0)
    return signal.fftconvolve(x, coeffs, mode="same")


def _gen_notch_coeffs(
    n_bands: int,
    min_f: float,
    max_f: float,
    min_bw: float,
    max_bw: float,
    min_coeff: int,
    max_coeff: int,
    min_g: float,
    max_g: float,
    sr: int,
    rng: np.random.Generator,
) -> np.ndarray:
    nyq = float(sr) / 2.0
    upper_limit = min(float(max_f), nyq - 2.0)
    lower_limit = min(float(min_f), max(1.0, upper_limit - 2.0))
    if upper_limit <= lower_limit:
        return np.array([1.0], dtype=np.float64)

    b = np.array([1.0], dtype=np.float64)
    for _ in range(n_bands):
        fc = float(rng.uniform(lower_limit, upper_limit))
        bw = float(rng.uniform(min_bw, max_bw))
        numtaps = int(rng.integers(min_coeff, max_coeff + 1))
        if numtaps < 3:
            numtaps = 3
        if numtaps % 2 == 0:
            numtaps += 1

        f1 = fc - bw / 2.0
        f2 = fc + bw / 2.0
        f1 = max(1.0, min(f1, nyq - 3.0))
        f2 = max(f1 + 1.0, min(f2, nyq - 1.0))
        if f1 >= f2:
            continue
        band = signal.firwin(numtaps, [f1, f2], pass_zero="bandstop", fs=float(sr))
        b = np.convolve(b, band)

    low_g, high_g = (min_g, max_g) if min_g <= max_g else (max_g, min_g)
    gain_db = float(rng.uniform(low_g, high_g))
    b = b * (10.0 ** (gain_db / 20.0))
    return b


def _lnl_convolutive_noise(
    x: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    *,
    n_f: int = 5,
    n_bands: int = 5,
    min_f: float = 20.0,
    max_f: float = 8000.0,
    min_bw: float = 100.0,
    max_bw: float = 1000.0,
    min_coeff: int = 10,
    max_coeff: int = 100,
    min_g: float = 0.0,
    max_g: float = 0.0,
    min_bias_lin_nonlin: float = 5.0,
    max_bias_lin_nonlin: float = 20.0,
) -> np.ndarray:
    if x.size == 0:
        return x.copy()
    x_safe = _norm_wav(x, always=False)
    y = np.zeros_like(x_safe)
    cur_min_g = min_g
    cur_max_g = max_g
    for order in range(n_f):
        if order == 1:
            cur_min_g = min_g - max_bias_lin_nonlin
            cur_max_g = max_g - min_bias_lin_nonlin
        coeffs = _gen_notch_coeffs(
            n_bands=n_bands,
            min_f=min_f,
            max_f=max_f,
            min_bw=min_bw,
            max_bw=max_bw,
            min_coeff=min_coeff,
            max_coeff=max_coeff,
            min_g=cur_min_g,
            max_g=cur_max_g,
            sr=sr,
            rng=rng,
        )
        y = y + _filter_fir(np.power(x_safe, order + 1), coeffs)
    y = y - float(np.mean(y))
    return _norm_wav(y, always=False)


def _isd_additive_noise(
    x: np.ndarray,
    rng: np.random.Generator,
    *,
    p: float = 10.0,
    g_sd: float = 2.0,
) -> np.ndarray:
    if x.size == 0:
        return x.copy()
    beta = float(rng.uniform(0.0, p))
    n_corrupt = min(x.size, int(round(x.size * (beta / 100.0))))
    y = x.copy()
    if n_corrupt > 0:
        indices = rng.choice(x.size, size=n_corrupt, replace=False)
        f_r = (2.0 * rng.random(n_corrupt) - 1.0) * (2.0 * rng.random(n_corrupt) - 1.0)
        y[indices] = y[indices] + g_sd * x[indices] * f_r
    return _norm_wav(y, always=False)


def _ssi_additive_noise(
    x: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    *,
    snr_min: float = 10.0,
    snr_max: float = 40.0,
    n_bands: int = 5,
    min_f: float = 20.0,
    max_f: float = 8000.0,
    min_bw: float = 100.0,
    max_bw: float = 1000.0,
    min_coeff: int = 10,
    max_coeff: int = 100,
    min_g: float = 0.0,
    max_g: float = 0.0,
) -> np.ndarray:
    if x.size == 0:
        return x.copy()
    noise = rng.standard_normal(x.size)
    coeffs = _gen_notch_coeffs(
        n_bands=n_bands,
        min_f=min_f,
        max_f=max_f,
        min_bw=min_bw,
        max_bw=max_bw,
        min_coeff=min_coeff,
        max_coeff=max_coeff,
        min_g=min_g,
        max_g=max_g,
        sr=sr,
        rng=rng,
    )
    noise = _filter_fir(noise, coeffs)
    x_norm = float(np.linalg.norm(x))
    noise_norm = float(np.linalg.norm(noise))
    if x_norm > 1e-12 and noise_norm > 1e-12:
        snr_db = float(rng.uniform(snr_min, snr_max))
        scaled_noise = (noise / noise_norm) * x_norm * (10.0 ** (-snr_db / 20.0))
        y = x + scaled_noise
    else:
        y = x.copy()
    return _norm_wav(y, always=False)


def process_rawboost_feature(
    x: np.ndarray,
    sr: int = 16000,
    algo: int = 5,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Apply RawBoost augmentation (algo 0=off, 1=LnL, 2=ISD, 3=SSI, 4=1+2+3, 5=1+2)."""
    if algo not in (0, 1, 2, 3, 4, 5):
        raise ValueError(f"Unsupported RawBoost algo: {algo!r} (expected 0..5)")
    if sr <= 0:
        raise ValueError(f"Sample rate must be positive, got {sr}")

    wav = _as_1d_float64(x)
    if algo == 0 or wav.size == 0:
        return wav.astype(np.float32, copy=True)

    gen = _ensure_rng(rng)
    if algo == 1:
        out = _lnl_convolutive_noise(wav, sr, gen)
    elif algo == 2:
        out = _isd_additive_noise(wav, gen)
    elif algo == 3:
        out = _ssi_additive_noise(wav, sr, gen)
    elif algo == 4:
        out = _lnl_convolutive_noise(wav, sr, gen)
        out = _isd_additive_noise(out, gen)
        out = _ssi_additive_noise(out, sr, gen)
    else:  # algo == 5
        out = _lnl_convolutive_noise(wav, sr, gen)
        out = _isd_additive_noise(out, gen)
    return np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)


def random_gain_jitter(
    x: np.ndarray,
    *,
    db_range: tuple[float, float] = (-6.0, 6.0),
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Apply uniform random gain jitter in decibels and clip to [-1, 1]."""
    low_db, high_db = float(db_range[0]), float(db_range[1])
    if low_db > high_db:
        raise ValueError(f"Invalid db_range: {db_range!r}")
    wav = _as_1d_float64(x)
    if wav.size == 0:
        return wav.astype(np.float32, copy=True)
    gen = _ensure_rng(rng)
    gain_db = float(gen.uniform(low_db, high_db))
    scale = 10.0 ** (gain_db / 20.0)
    out = np.clip(wav * scale, -1.0, 1.0)
    return out.astype(np.float32)


def g711_mulaw_roundtrip(x: np.ndarray) -> np.ndarray:
    """Apply deterministic ITU-T G.711 mu-law (mu=255) 8-bit companding roundtrip."""
    wav = np.clip(_as_1d_float64(x), -1.0, 1.0)
    if wav.size == 0:
        return wav.astype(np.float32, copy=True)
    mu = 255.0
    encoded = np.sign(wav) * np.log1p(mu * np.abs(wav)) / np.log1p(mu)
    quantized = np.round(encoded * 127.0) / 127.0
    decoded = np.sign(quantized) * (np.power(1.0 + mu, np.abs(quantized)) - 1.0) / mu
    return np.clip(decoded, -1.0, 1.0).astype(np.float32)


def g711_alaw_roundtrip(x: np.ndarray) -> np.ndarray:
    """Apply deterministic ITU-T G.711 A-law (A=87.6) 8-bit companding roundtrip."""
    wav = np.clip(_as_1d_float64(x), -1.0, 1.0)
    if wav.size == 0:
        return wav.astype(np.float32, copy=True)
    a_param = 87.6
    inv_a = 1.0 / a_param
    denom = 1.0 + np.log(a_param)
    abs_x = np.abs(wav)
    safe_abs = np.maximum(abs_x, inv_a)
    compressed = np.where(
        abs_x < inv_a,
        (a_param * abs_x) / denom,
        (1.0 + np.log(a_param * safe_abs)) / denom,
    )
    encoded = np.sign(wav) * compressed
    quantized = np.round(encoded * 127.0) / 127.0
    abs_q = np.abs(quantized)
    thresh = 1.0 / denom
    expanded = np.where(
        abs_q < thresh,
        (abs_q * denom) / a_param,
        np.exp(abs_q * denom - 1.0) / a_param,
    )
    decoded = np.sign(quantized) * expanded
    return np.clip(decoded, -1.0, 1.0).astype(np.float32)


def random_telephone_bandpass(
    x: np.ndarray,
    sr: int = 16000,
    *,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Apply a random zero-phase Butterworth telephone bandpass filter (sosfiltfilt)."""
    if sr <= 0:
        raise ValueError(f"Sample rate must be positive, got {sr}")
    wav = _as_1d_float64(x)
    if wav.size == 0:
        return wav.astype(np.float32, copy=True)

    gen = _ensure_rng(rng)
    nyq = float(sr) / 2.0
    low_hz = float(gen.uniform(200.0, 350.0))
    high_hz = float(gen.uniform(3200.0, 3800.0))
    low_hz = min(low_hz, nyq * 0.25)
    high_hz = min(high_hz, nyq * 0.95)
    if low_hz >= high_hz:
        return wav.astype(np.float32, copy=True)

    sos = signal.butter(4, [low_hz, high_hz], btype="bandpass", fs=float(sr), output="sos")
    min_padlen = 3 * (2 * sos.shape[0] + 1)
    if wav.size > min_padlen:
        filtered = signal.sosfiltfilt(sos, wav)
    else:
        filtered = signal.sosfilt(sos, wav)
    return np.nan_to_num(filtered, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)


def random_packet_loss(
    x: np.ndarray,
    sr: int = 16000,
    *,
    frame_ms: float = 20.0,
    max_drop_rate: float = 0.10,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Simulate VoIP/cellular packet loss by zeroing randomly dropped frames."""
    if sr <= 0:
        raise ValueError(f"Sample rate must be positive, got {sr}")
    if frame_ms <= 0.0:
        raise ValueError(f"frame_ms must be positive, got {frame_ms}")
    if not (0.0 <= max_drop_rate <= 1.0):
        raise ValueError(f"max_drop_rate must lie in [0, 1], got {max_drop_rate}")

    wav = _as_1d_float64(x)
    if wav.size == 0 or max_drop_rate == 0.0:
        return wav.astype(np.float32, copy=True)

    gen = _ensure_rng(rng)
    drop_rate = float(gen.uniform(0.0, max_drop_rate))
    frame_len = max(1, int(round(float(sr) * frame_ms / 1000.0)))
    n_frames = (wav.size + frame_len - 1) // frame_len
    drop_mask = gen.random(n_frames) < drop_rate
    out = wav.copy()
    for idx in np.flatnonzero(drop_mask):
        start = int(idx) * frame_len
        end = min(wav.size, start + frame_len)
        out[start:end] = 0.0
    return out.astype(np.float32)


def apply_channel_aug_chain(
    x: np.ndarray,
    sr: int = 16000,
    *,
    rng: np.random.Generator | int | None = None,
    rawboost_algo: int = 0,
    gain_db: float = 0.0,
    prob_codec: float = 0.0,
    prob_bandpass: float = 0.0,
    prob_packet_loss: float = 0.0,
) -> np.ndarray:
    """Apply an opt-in, deterministic chain of RawBoost and channel augmentations."""
    if gain_db < 0.0:
        raise ValueError(f"gain_db must be non-negative, got {gain_db}")
    for name, prob in (
        ("prob_codec", prob_codec),
        ("prob_bandpass", prob_bandpass),
        ("prob_packet_loss", prob_packet_loss),
    ):
        if not (0.0 <= prob <= 1.0):
            raise ValueError(f"{name} must lie in [0, 1], got {prob}")

    out = _as_1d_float64(x).astype(np.float32, copy=True)
    if out.size == 0:
        return out
    if (
        rawboost_algo == 0
        and gain_db == 0.0
        and prob_codec == 0.0
        and prob_bandpass == 0.0
        and prob_packet_loss == 0.0
    ):
        return out

    gen = _ensure_rng(rng)
    if rawboost_algo > 0:
        out = process_rawboost_feature(out, sr=sr, algo=rawboost_algo, rng=gen)
    if prob_bandpass > 0.0 and gen.random() < prob_bandpass:
        out = random_telephone_bandpass(out, sr=sr, rng=gen)
    if prob_codec > 0.0 and gen.random() < prob_codec:
        if gen.random() < 0.5:
            out = g711_mulaw_roundtrip(out)
        else:
            out = g711_alaw_roundtrip(out)
    if prob_packet_loss > 0.0 and gen.random() < prob_packet_loss:
        out = random_packet_loss(out, sr=sr, rng=gen)
    if gain_db > 0.0:
        out = random_gain_jitter(out, db_range=(-gain_db, gain_db), rng=gen)
    return np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
