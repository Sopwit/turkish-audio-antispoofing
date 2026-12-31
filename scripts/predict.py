#!/usr/bin/env python3
"""TÜBİTAK 2209-A jury demo CLI for single-file Turkish speech spoof detection."""

from __future__ import annotations

import argparse
import html
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
AASIST_SOURCE = ROOT / "aasist-source"
for candidate in (str(SCRIPTS_DIR), str(AASIST_SOURCE)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from reproducibility import git_commit_info, portable_path, sha256_file  # noqa: E402
from streaming_audio import (  # noqa: E402
    RemoteAudioWindows,
    SAMPLE_RATE,
    TorchWindowScorer,
    WINDOW_SAMPLES,
)

SOFTMAX_LOCK_VERSION = "genuine-softmax-threshold-v1"
LLR_LOCK_VERSION = "genuine-llr-threshold-v1"


def _sigmoid(value: float) -> float:
    """Numerically stable logistic sigmoid for mapping LLR to display probability."""
    if value >= 0.0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def _display_spoof_threshold(threshold: float, score_mode: str) -> float:
    if score_mode == "llr":
        return float(1.0 - _sigmoid(threshold))
    return float(1.0 - threshold)


def resolve_device(requested: str) -> str:
    """Resolve ``auto``/``cpu``/``cuda``/``mps`` into an available PyTorch device."""
    import torch

    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return requested


def _decode_with_ffmpeg(audio_path: Path) -> tuple[bytes, dict[str, Any]]:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            f"soundfile could not decode {audio_path.name} and ffmpeg is not installed on PATH"
        )
    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed to decode {audio_path.name}: {detail}")
    pcm = proc.stdout
    if len(pcm) < 2:
        raise ValueError(f"Decoded audio is empty: {audio_path}")
    if len(pcm) % 2:
        pcm = pcm[:-1]
    n_samples = len(pcm) // 2
    return pcm, {
        "decode_backend": "ffmpeg",
        "original_sample_rate": None,
        "sample_rate": SAMPLE_RATE,
        "samples": n_samples,
        "duration_s": n_samples / float(SAMPLE_RATE),
    }


def decode_audio_to_pcm16le(audio_path: Path) -> tuple[bytes, dict[str, Any]]:
    """Decode WAV/FLAC/OGG/Opus/MP3/WebM/8kHz audio to mono 16 kHz PCM16LE bytes."""
    import numpy as np

    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    try:
        import soundfile as sf

        data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        if data.shape[0] == 0 or sr <= 0:
            raise ValueError(f"Empty audio file: {audio_path}")
        mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
        orig_sr = int(sr)
        if orig_sr != SAMPLE_RATE:
            from scipy import signal

            gcd = math.gcd(SAMPLE_RATE, orig_sr)
            mono = signal.resample_poly(
                mono, SAMPLE_RATE // gcd, orig_sr // gcd
            ).astype(np.float32, copy=False)
        clipped = np.clip(mono, -1.0, 1.0)
        pcm16 = np.rint(clipped * 32767.0).astype("<i2").tobytes()
        n_samples = int(clipped.shape[0])
        if n_samples == 0:
            raise ValueError(f"Empty audio file after resampling: {audio_path}")
        return pcm16, {
            "decode_backend": "soundfile",
            "original_sample_rate": orig_sr,
            "sample_rate": SAMPLE_RATE,
            "samples": n_samples,
            "duration_s": n_samples / float(SAMPLE_RATE),
        }
    except Exception:
        return _decode_with_ffmpeg(audio_path)


def load_threshold_lock(
    lock_path: Path,
    weights_path: Path,
    config_path: Path,
) -> dict[str, Any]:
    """Validate and load a frozen genuine-softmax or genuine-LLR threshold lock JSON."""
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if not isinstance(lock, dict):
        raise ValueError("Threshold lock must be a JSON object")

    expected_ckpt = sha256_file(weights_path)
    expected_cfg = sha256_file(config_path)
    if lock.get("checkpoint_sha256") != expected_ckpt:
        raise ValueError("Threshold lock checkpoint_sha256 does not match --weights")
    if lock.get("config_sha256") != expected_cfg:
        raise ValueError("Threshold lock config_sha256 does not match --config")

    version = lock.get("version")
    lock_score_mode = lock.get("score_mode")
    if version == SOFTMAX_LOCK_VERSION:
        score_mode = "softmax"
    elif version == LLR_LOCK_VERSION:
        score_mode = "llr"
    elif version is None:
        if lock_score_mode is None:
            score_mode = "softmax"
        elif lock_score_mode in ("softmax", "llr"):
            score_mode = str(lock_score_mode)
        else:
            raise ValueError(f"Unsupported threshold lock score_mode: {lock_score_mode!r}")
    else:
        raise ValueError(
            f"Unsupported threshold lock version {version!r}; expected "
            f"{SOFTMAX_LOCK_VERSION!r} or {LLR_LOCK_VERSION!r}"
        )

    if lock_score_mode is not None and lock_score_mode != score_mode:
        raise ValueError(
            f"Threshold lock version {version!r} conflicts with score_mode {lock_score_mode!r}"
        )

    threshold = lock.get("threshold")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
    ):
        raise ValueError("Threshold lock contains an invalid genuine-score threshold")
    if score_mode == "softmax" and not (0.0 <= threshold <= 1.0):
        raise ValueError("Threshold lock contains an invalid genuine-score threshold")

    lock_temperature = lock.get("temperature")
    if lock_temperature is not None:
        if (
            isinstance(lock_temperature, bool)
            or not isinstance(lock_temperature, (int, float))
            or not math.isfinite(lock_temperature)
            or lock_temperature <= 0.0
        ):
            raise ValueError("Threshold lock contains an invalid temperature")
        lock_temperature = float(lock_temperature)

    return {
        "threshold": float(threshold),
        "score_mode": score_mode,
        "lock_version": version or (LLR_LOCK_VERSION if score_mode == "llr" else SOFTMAX_LOCK_VERSION),
        "lock_temperature": lock_temperature,
        "threshold_source": "lock",
        "lock_path": portable_path(lock_path),
        "lock_sha256": sha256_file(lock_path),
        "threshold_selected_on": lock.get("threshold_selected_on"),
        "arm": lock.get("arm"),
        "seed": lock.get("seed"),
    }


def aggregate_window_scores(
    window_scores: list[dict[str, Any]],
    threshold: float,
    *,
    score_mode: str = "softmax",
) -> dict[str, Any]:
    """Aggregate per-window genuine scores into a clip-level verdict and timeline."""
    if score_mode not in ("softmax", "llr"):
        raise ValueError(f"Unsupported score_mode: {score_mode!r}")

    timeline: list[dict[str, Any]] = []
    for idx, item in enumerate(window_scores):
        raw_score = float(item["genuine_score"])
        if "genuine_prob" in item:
            genuine_prob = float(item["genuine_prob"])
        elif score_mode == "llr":
            genuine_prob = _sigmoid(raw_score)
        else:
            genuine_prob = raw_score
        if "spoof_prob" in item:
            spoof_prob = float(item["spoof_prob"])
        else:
            spoof_prob = float(1.0 - genuine_prob)
        start_s = item["start_sample"] / float(SAMPLE_RATE)
        end_s = item["end_sample"] / float(SAMPLE_RATE)
        flagged = bool(item["flagged"])
        timeline.append({
            "index": idx,
            "start_sample": int(item["start_sample"]),
            "end_sample": int(item["end_sample"]),
            "start_s": start_s,
            "end_s": end_s,
            "genuine_score": raw_score,
            "genuine_probability": genuine_prob,
            "spoof_probability": spoof_prob,
            "flagged": flagged,
            "verdict": "SPOOF" if flagged else "GENUINE",
        })

    if not timeline:
        return {
            "verdict": "ABSTAIN_NO_SPEECH",
            "score_mode": score_mode,
            "genuine_score": None,
            "genuine_probability": None,
            "spoof_probability": None,
            "max_window_spoof_probability": None,
            "flagged_windows": 0,
            "total_windows": 0,
            "windows": [],
        }

    mean_score = sum(w["genuine_score"] for w in timeline) / len(timeline)
    if score_mode == "llr":
        mean_genuine = _sigmoid(mean_score)
    else:
        mean_genuine = sum(w["genuine_probability"] for w in timeline) / len(timeline)
    mean_spoof = 1.0 - mean_genuine
    max_spoof = max(w["spoof_probability"] for w in timeline)
    flagged_count = sum(1 for w in timeline if w["flagged"])
    verdict = "SPOOF" if mean_score < threshold else "GENUINE"
    return {
        "verdict": verdict,
        "score_mode": score_mode,
        "genuine_score": float(mean_score),
        "genuine_probability": float(mean_genuine),
        "spoof_probability": float(mean_spoof),
        "max_window_spoof_probability": float(max_spoof),
        "flagged_windows": flagged_count,
        "total_windows": len(timeline),
        "windows": timeline,
    }


def render_terminal_summary(result: dict[str, Any], *, bar_width: int = 24) -> str:
    """Format a clean TÜBİTAK demo summary card and ASCII risk timeline."""
    verdict = result["verdict"]
    score_mode = result.get("score_mode", "softmax")
    threshold = float(result["threshold"])
    spoof_threshold = (
        float(result["spoof_threshold"])
        if result.get("spoof_threshold") is not None
        else _display_spoof_threshold(threshold, score_mode)
    )
    audio_info = result["audio"]
    prov = result["provenance"]

    lines = [
        "=" * 68,
        "  TUBITAK 2209-A | Turkish Speech Anti-Spoofing Inference",
        "=" * 68,
        f"  Audio            : {audio_info['name']} ({audio_info['duration_s']:.2f}s, {audio_info['decode_backend']})",
        f"  Verdict          : {verdict}",
    ]
    if verdict == "ABSTAIN_NO_SPEECH":
        lines.append("  Spoof Prob       : N/A (no voiced speech detected)")
        lines.append("  Genuine Prob     : N/A")
    else:
        lines.append(f"  Spoof Prob       : {result['spoof_probability']:.4f} (max window: {result['max_window_spoof_probability']:.4f})")
        lines.append(f"  Genuine Prob     : {result['genuine_probability']:.4f}")
        if score_mode == "llr" and result.get("genuine_score") is not None:
            lines.append(f"  Genuine LLR      : {result['genuine_score']:.4f}")
    if score_mode == "llr":
        thresh_label = (
            f"genuine LLR >= {threshold:.4f} (spoof prob > {spoof_threshold:.4f})"
            if result["threshold_source"] == "lock"
            else f"genuine LLR >= {threshold:.4f} [UNSAFE OVERRIDE]"
        )
    else:
        thresh_label = (
            f"genuine >= {threshold:.4f} (spoof > {spoof_threshold:.4f})"
            if result["threshold_source"] == "lock"
            else f"genuine >= {threshold:.4f} [UNSAFE OVERRIDE]"
        )
    lines.extend([
        f"  Score Mode       : {score_mode}",
        f"  Threshold        : {thresh_label}",
        f"  Temperature      : {result['temperature']:.4f}",
        f"  Inference / RTF  : {result['inference_seconds']:.3f}s / RTF {result['rtf']:.4f} ({prov['device']})",
        f"  Windows Flagged  : {result['flagged_windows']}/{result['total_windows']}",
    ])
    if result["threshold_source"] != "lock":
        lines.append("  WARNING          : Running with --unsafe-threshold (no verified threshold lock!)")

    lines.append("-" * 68)
    lines.append(f"  Window Risk Timeline (spoof prob, alert > {spoof_threshold:.3f}):")
    if not result["windows"]:
        lines.append("    [No voiced windows above VAD gate -> ABSTAIN_NO_SPEECH]")
    else:
        for w in result["windows"]:
            prob = w["spoof_probability"]
            filled = int(round(max(0.0, min(1.0, prob)) * bar_width))
            bar = "#" * filled + "." * (bar_width - filled)
            tag = "SPOOF" if w["flagged"] else "GENUINE"
            lines.append(
                f"    {w['start_s']:6.2f}s - {w['end_s']:6.2f}s | {bar} | {prob:0.3f} [{tag}]"
            )
    lines.append("=" * 68)
    return "\n".join(lines)


def _render_svg_timeline(result: dict[str, Any]) -> str:
    width = 760
    height = 240
    pad_l, pad_r, pad_t, pad_b = 58, 24, 24, 42
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    duration = max(float(result["audio"]["duration_s"]), 1e-3)
    score_mode = result.get("score_mode", "softmax")
    spoof_threshold = (
        float(result["spoof_threshold"])
        if result.get("spoof_threshold") is not None
        else _display_spoof_threshold(float(result["threshold"]), score_mode)
    )
    windows = result["windows"]

    def x_px(sec: float) -> float:
        return pad_l + (max(0.0, min(duration, sec)) / duration) * plot_w

    def y_px(prob: float) -> float:
        return pad_t + (1.0 - max(0.0, min(1.0, prob))) * plot_h

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="auto" role="img" '
        f'aria-label="Spoof probability timeline" xmlns="http://www.w3.org/2000/svg">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="10" fill="#0f172a"/>',
    ]

    # Grid lines and Y labels
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = y_px(tick)
        parts.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" '
            f'stroke="#1e293b" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 10}" y="{yy + 4:.1f}" fill="#94a3b8" font-size="11" '
            f'text-anchor="end" font-family="monospace">{tick:.2f}</text>'
        )

    # X axis ticks
    for idx in range(5):
        sec = duration * idx / 4.0
        xx = x_px(sec)
        parts.append(
            f'<text x="{xx:.1f}" y="{height - 14}" fill="#94a3b8" font-size="11" '
            f'text-anchor="middle" font-family="monospace">{sec:.1f}s</text>'
        )

    # Threshold line
    ty = y_px(spoof_threshold)
    parts.append(
        f'<line x1="{pad_l}" y1="{ty:.1f}" x2="{width - pad_r}" y2="{ty:.1f}" '
        f'stroke="#f59e0b" stroke-width="2" stroke-dasharray="6,4"/>'
    )
    parts.append(
        f'<text x="{width - pad_r - 4}" y="{max(pad_t + 12, ty - 6):.1f}" fill="#fbbf24" '
        f'font-size="11" text-anchor="end" font-family="monospace">'
        f'Spoof Threshold ({spoof_threshold:.3f})</text>'
    )

    if not windows:
        parts.append(
            f'<text x="{pad_l + plot_w / 2:.1f}" y="{pad_t + plot_h / 2:.1f}" fill="#cbd5e1" '
            f'font-size="14" text-anchor="middle" font-family="sans-serif">'
            f'No voiced speech detected (ABSTAIN_NO_SPEECH)</text>'
        )
    else:
        poly_points: list[str] = []
        for w in windows:
            mid_s = 0.5 * (w["start_s"] + w["end_s"])
            x1 = x_px(w["start_s"])
            x2 = x_px(w["end_s"])
            yy = y_px(w["spoof_probability"])
            bar_h = max(2.0, y_px(0.0) - yy)
            color = "#ef4444" if w["flagged"] else "#22c55e"
            parts.append(
                f'<rect x="{x1:.1f}" y="{yy:.1f}" width="{max(4.0, x2 - x1):.1f}" '
                f'height="{bar_h:.1f}" fill="{color}" fill-opacity="0.22" rx="2"/>'
            )
            poly_points.append(f"{x_px(mid_s):.1f},{yy:.1f}")

        if len(poly_points) >= 2:
            parts.append(
                f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.5" '
                f'points="{" ".join(poly_points)}"/>'
            )

        for w in windows:
            mid_s = 0.5 * (w["start_s"] + w["end_s"])
            cx = x_px(mid_s)
            cy = y_px(w["spoof_probability"])
            color = "#ef4444" if w["flagged"] else "#22c55e"
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="{color}" '
                f'stroke="#0f172a" stroke-width="1.5"/>'
            )

    parts.append(
        f'<text x="16" y="{pad_t + plot_h / 2:.1f}" fill="#cbd5e1" font-size="11" '
        f'text-anchor="middle" font-family="sans-serif" '
        f'transform="rotate(-90 16 {pad_t + plot_h / 2:.1f})">P(Spoof)</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def render_html_report(result: dict[str, Any]) -> str:
    """Render a zero-dependency self-contained HTML report with SVG timeline and provenance."""
    verdict = result["verdict"]
    badge_bg = {"SPOOF": "#dc2626", "GENUINE": "#16a34a", "ABSTAIN_NO_SPEECH": "#d97706"}.get(verdict, "#475569")
    audio = result["audio"]
    prov = result["provenance"]
    spoof_str = f"{result['spoof_probability']:.4f}" if result["spoof_probability"] is not None else "N/A"
    genuine_str = f"{result['genuine_probability']:.4f}" if result["genuine_probability"] is not None else "N/A"
    svg = _render_svg_timeline(result)

    warning_html = ""
    if result["threshold_source"] != "lock":
        warning_html = (
            '<div class="banner">WARNING: Unverified <code>--unsafe-threshold</code> override in use. '
            'Use a locked dev threshold file (<code>--lock</code>) for audited evaluations.</div>'
        )

    rows_html = []
    for w in result["windows"]:
        status_cls = "tag-spoof" if w["flagged"] else "tag-genuine"
        rows_html.append(
            f"<tr>"
            f"<td>{w['index'] + 1}</td>"
            f"<td>{w['start_s']:.2f}s</td>"
            f"<td>{w['end_s']:.2f}s</td>"
            f"<td>{w['spoof_probability']:.4f}</td>"
            f"<td>{w['genuine_probability']:.4f}</td>"
            f'<td><span class="{status_cls}">{html.escape(w["verdict"])}</span></td>'
            f"</tr>"
        )
    table_body = (
        "\n".join(rows_html)
        if rows_html
        else '<tr><td colspan="6" style="text-align:center;color:#94a3b8;">No voiced windows detected</td></tr>'
    )

    e = html.escape
    git_commit = str((prov.get("git") or {}).get("commit") or "-")
    lock_sha = str(prov.get("lock_sha256") or "UNSAFE_OVERRIDE")
    score_mode = str(result.get("score_mode") or "softmax")
    threshold_kpi_label = "Genuine LLR Threshold" if score_mode == "llr" else "Genuine Threshold"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TÜBİTAK 2209-A Spoof Detection Report - {e(audio['name'])}</title>
<style>
  body {{ margin: 0; padding: 24px; background: #020617; color: #e2e8f0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
  .wrap {{ max-width: 860px; margin: 0 auto; }}
  .card {{ background: #0f172a; border: 1px solid #1e293b; border-radius: 12px; padding: 20px; margin-bottom: 18px; }}
  .header {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }}
  .title {{ margin: 0; font-size: 20px; }}
  .sub {{ color: #94a3b8; font-size: 13px; margin-top: 4px; }}
  .badge {{ background: {badge_bg}; color: #fff; padding: 8px 16px; border-radius: 999px; font-weight: 700; letter-spacing: 0.04em; }}
  .banner {{ background: #451a03; border: 1px solid #f59e0b; color: #fde68a; border-radius: 8px; padding: 12px 14px; margin-bottom: 18px; font-size: 13px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; }}
  .kpi {{ background: #1e293b; border-radius: 8px; padding: 12px; }}
  .kpi-label {{ font-size: 11px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-val {{ font-size: 20px; font-weight: 700; margin-top: 4px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #1e293b; text-align: left; }}
  th {{ color: #94a3b8; font-weight: 600; }}
  .tag-spoof {{ color: #fca5a5; font-weight: 700; }}
  .tag-genuine {{ color: #86efac; font-weight: 700; }}
  .prov-grid {{ display: grid; grid-template-columns: 180px 1fr; gap: 6px 12px; font-size: 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .prov-key {{ color: #94a3b8; }}
  .prov-val {{ word-break: break-all; color: #e2e8f0; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="card header">
    <div>
      <h1 class="title">Turkish Speech Anti-Spoofing Report</h1>
      <div class="sub">TÜBİTAK 2209-A Demo &middot; {e(audio['name'])} ({audio['duration_s']:.2f}s via {e(audio['decode_backend'])})</div>
    </div>
    <div class="badge">{e(verdict)}</div>
  </div>
  {warning_html}
  <div class="card grid">
    <div class="kpi"><div class="kpi-label">Spoof Probability</div><div class="kpi-val">{e(spoof_str)}</div></div>
    <div class="kpi"><div class="kpi-label">Genuine Probability</div><div class="kpi-val">{e(genuine_str)}</div></div>
    <div class="kpi"><div class="kpi-label">{e(threshold_kpi_label)}</div><div class="kpi-val">{result['threshold']:.4f}</div></div>
    <div class="kpi"><div class="kpi-label">RTF / Latency</div><div class="kpi-val">{result['rtf']:.4f} ({result['inference_seconds']:.2f}s)</div></div>
    <div class="kpi"><div class="kpi-label">Flagged Windows</div><div class="kpi-val">{result['flagged_windows']} / {result['total_windows']}</div></div>
  </div>
  <div class="card">
    <h2 style="margin:0 0 12px 0;font-size:15px;">Per-Window Spoof Probability Timeline</h2>
    {svg}
  </div>
  <div class="card">
    <h2 style="margin:0 0 12px 0;font-size:15px;">Window Breakdown</h2>
    <table>
      <thead><tr><th>#</th><th>Start</th><th>End</th><th>P(Spoof)</th><th>P(Genuine)</th><th>Verdict</th></tr></thead>
      <tbody>{table_body}</tbody>
    </table>
  </div>
  <div class="card">
    <h2 style="margin:0 0 12px 0;font-size:15px;">Provenance</h2>
    <div class="prov-grid">
      <div class="prov-key">Audio SHA-256</div><div class="prov-val">{e(str(audio['sha256']))}</div>
      <div class="prov-key">Checkpoint SHA-256</div><div class="prov-val">{e(str(prov['checkpoint_sha256']))}</div>
      <div class="prov-key">Config SHA-256</div><div class="prov-val">{e(str(prov['config_sha256']))}</div>
      <div class="prov-key">Threshold Lock SHA-256</div><div class="prov-val">{e(lock_sha)}</div>
      <div class="prov-key">Threshold Source</div><div class="prov-val">{e(str(result['threshold_source']))}</div>
      <div class="prov-key">Score Mode</div><div class="prov-val">{e(score_mode)}</div>
      <div class="prov-key">Temperature</div><div class="prov-val">{result['temperature']:.4f}</div>
      <div class="prov-key">Device</div><div class="prov-val">{e(str(prov['device']))}</div>
      <div class="prov-key">Git Commit</div><div class="prov-val">{e(git_commit)}</div>
    </div>
  </div>
</div>
</body>
</html>
"""


def run_prediction(
    audio_path: Path,
    weights_path: Path,
    config_path: Path,
    *,
    lock_path: Path | None = None,
    unsafe_threshold: float | None = None,
    temperature: float = 1.0,
    device_name: str = "auto",
    batch_size: int = 8,
    minimum_voiced: float = 0.2,
    pad_short: bool = True,
) -> dict[str, Any]:
    """Decode audio, score voiced windows with AASIST-L, and return structured results."""
    import torch
    from train_turkish import build_model

    if (lock_path is None) == (unsafe_threshold is None):
        raise ValueError("Provide exactly one of lock_path or unsafe_threshold")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature <= 0.0
    ):
        raise ValueError("temperature must be a finite positive number")

    if lock_path is not None:
        lock_info = load_threshold_lock(lock_path, weights_path, config_path)
        threshold = lock_info["threshold"]
        score_mode = lock_info["score_mode"]
        if (
            score_mode == "softmax"
            and not math.isclose(float(temperature), 1.0, rel_tol=0.0, abs_tol=1e-9)
            and not math.isclose(threshold, 0.5, rel_tol=0.0, abs_tol=1e-9)
            and (
                lock_info["lock_temperature"] is None
                or not math.isclose(
                    lock_info["lock_temperature"],
                    float(temperature),
                    rel_tol=0.0,
                    abs_tol=1e-9,
                )
            )
        ):
            print(
                f"WARNING: --temperature={float(temperature):.4f} is used with a softmax threshold lock "
                f"(threshold={threshold:.4f} != 0.5) that has no matching temperature; "
                "temperature scaling shifts the softmax decision boundary.",
                file=sys.stderr,
            )
    else:
        assert unsafe_threshold is not None
        if not math.isfinite(unsafe_threshold) or not (0.0 <= unsafe_threshold <= 1.0):
            raise ValueError("--unsafe-threshold must be finite and in [0, 1]")
        threshold = float(unsafe_threshold)
        score_mode = "softmax"
        lock_info = {
            "threshold": threshold,
            "score_mode": score_mode,
            "lock_version": None,
            "lock_temperature": None,
            "threshold_source": "unsafe_override",
            "lock_path": None,
            "lock_sha256": None,
            "threshold_selected_on": None,
            "arm": None,
            "seed": None,
        }

    pcm16le, audio_meta = decode_audio_to_pcm16le(audio_path)
    audio_meta["name"] = audio_path.name
    audio_meta["path"] = portable_path(audio_path)
    audio_meta["sha256"] = sha256_file(audio_path)

    stream = RemoteAudioWindows(minimum_voiced=minimum_voiced)
    windows = stream.feed_pcm16le(pcm16le, 0)
    windows.extend(stream.flush(pad_short=pad_short))

    resolved_device = resolve_device(device_name)
    device = torch.device(resolved_device)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("model_config", {}).get("nb_samp", WINDOW_SAMPLES) != WINDOW_SAMPLES:
        raise ValueError(f"Expected model nb_samp == {WINDOW_SAMPLES}")

    model = build_model(config, device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    scorer = TorchWindowScorer(
        model,
        device,
        threshold,
        temperature=temperature,
        score_mode=score_mode,
    )

    t0 = time.perf_counter()
    window_scores = scorer.score_batch(windows, batch_size=batch_size) if windows else []
    inference_seconds = time.perf_counter() - t0
    duration_s = float(audio_meta["duration_s"])
    rtf = inference_seconds / duration_s if duration_s > 0.0 else 0.0

    summary = aggregate_window_scores(window_scores, threshold, score_mode=score_mode)
    return {
        "schema_version": 1,
        **summary,
        "threshold": threshold,
        "spoof_threshold": _display_spoof_threshold(threshold, score_mode),
        "threshold_source": lock_info["threshold_source"],
        "temperature": float(temperature),
        "inference_seconds": float(inference_seconds),
        "rtf": float(rtf),
        "audio": audio_meta,
        "provenance": {
            "weights_path": portable_path(weights_path),
            "checkpoint_sha256": sha256_file(weights_path),
            "config_path": portable_path(config_path),
            "config_sha256": sha256_file(config_path),
            "lock_path": lock_info["lock_path"],
            "lock_sha256": lock_info["lock_sha256"],
            "lock_version": lock_info["lock_version"],
            "score_mode": score_mode,
            "threshold_selected_on": lock_info["threshold_selected_on"],
            "arm": lock_info["arm"],
            "seed": lock_info["seed"],
            "device": resolved_device,
            "git": git_commit_info(),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="?", type=Path, help="Path to input audio file")
    parser.add_argument("--audio", dest="audio_opt", type=Path, help="Alternative flag for input audio path")
    parser.add_argument("--weights", type=Path, required=True, help="Path to AASIST-L checkpoint (.pth)")
    parser.add_argument("--config", type=Path, required=True, help="Path to AASIST-L config JSON")
    thresh_group = parser.add_mutually_exclusive_group(required=True)
    thresh_group.add_argument("--lock", type=Path, help="Frozen threshold_lock.json matching weights/config")
    thresh_group.add_argument(
        "--unsafe-threshold",
        type=float,
        help="Explicit genuine-score threshold override in [0, 1] (unverified)",
    )
    parser.add_argument("--temperature", type=float, default=1.0, help="Softmax/LLR temperature (> 0, default: 1.0)")
    parser.add_argument("--batch-size", type=int, default=8, help="Mini-batch size for window scoring")
    parser.add_argument("--minimum-voiced", type=float, default=0.2, help="Minimum voiced fraction per window")
    parser.add_argument("--no-pad-short", action="store_true", help="Do not wrap-pad short clips (<4.04s)")
    parser.add_argument("--json-output", type=Path, default=None, help="Optional path to save JSON report")
    parser.add_argument("--html-report", type=Path, default=None, help="Optional path to save self-contained HTML report")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing --json-output or --html-report files",
    )
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    args = parser.parse_args(argv)

    if args.audio and args.audio_opt:
        parser.error("Specify audio either positionally or via --audio, not both")
    audio_path = args.audio or args.audio_opt
    if audio_path is None:
        parser.error("An input audio file path is required")
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if not args.overwrite:
        for flag, out_path in (("--json-output", args.json_output), ("--html-report", args.html_report)):
            if out_path is not None and out_path.exists():
                parser.error(
                    f"{flag} path already exists (pass --overwrite to replace): {out_path}"
                )

    try:
        result = run_prediction(
            audio_path=audio_path,
            weights_path=args.weights,
            config_path=args.config,
            lock_path=args.lock,
            unsafe_threshold=args.unsafe_threshold,
            temperature=args.temperature,
            device_name=args.device,
            batch_size=args.batch_size,
            minimum_voiced=args.minimum_voiced,
            pad_short=not args.no_pad_short,
        )
    except (ValueError, FileNotFoundError, RuntimeError, json.JSONDecodeError) as error:
        parser.error(str(error))

    print(render_terminal_summary(result))

    write_mode = "w" if args.overwrite else "x"
    try:
        if args.json_output is not None:
            args.json_output.parent.mkdir(parents=True, exist_ok=True)
            with args.json_output.open(write_mode, encoding="utf-8") as handle:
                handle.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        if args.html_report is not None:
            args.html_report.parent.mkdir(parents=True, exist_ok=True)
            with args.html_report.open(write_mode, encoding="utf-8") as handle:
                handle.write(render_html_report(result))
    except FileExistsError as error:
        parser.error(f"Output file already exists (pass --overwrite to replace): {error.filename}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
