#!/usr/bin/env python3
"""Create a manifest using FFmpeg G.711/GSM/AMR/Opus/G.722/G.726/iLBC codec round-trips."""

import argparse
import json
import math
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from aasist_protocol import sha256
from project_paths import audio_path, stored_audio_path


CODEC_CONFIG = Path(__file__).resolve().parent / "config/telephone-codecs-v2.json"
CODEC_CONFIG_V3 = Path(__file__).resolve().parent / "config/telephone-codecs-v3.json"

ENCODER_OPTIONS = {
    "bitrate_bps": "-b:a", "vbr": "-vbr", "application": "-application",
    "frame_duration_ms": "-frame_duration", "cutoff_hz": "-cutoff",
    "packet_loss_percent": "-packet_loss", "fec": "-fec",
}


def codec_arguments(settings):
    args = []
    pre_filters = settings.get("pre_filters")
    if pre_filters:
        filter_chain = (
            ",".join(pre_filters)
            if isinstance(pre_filters, (list, tuple))
            else str(pre_filters)
        )
        args.extend(["-af", filter_chain])
    args.extend([
        "-ar", str(settings["sample_rate_hz"]), "-ac", str(settings["channels"]),
        "-c:a", settings["codec"],
        *(val for key, flag in ENCODER_OPTIONS.items() if key in settings
          for val in (flag, str(settings[key]))),
    ])
    return args


def apply_gilbert_elliott_loss(
    audio,
    sr,
    *,
    loss_rate=0.0,
    mean_burst=2.5,
    frame_ms=20.0,
    seed=0,
):
    """Apply deterministic 2-state Gilbert-Elliott bursty packet loss to a waveform.

    Pure-NumPy implementation using a Markov chain with Good (received) and Bad (lost)
    states parameterized by target steady-state `loss_rate` and `mean_burst` frames.
    """
    import numpy as np

    if sr <= 0:
        raise ValueError("Sample rate must be positive")
    if not (0.0 <= loss_rate <= 1.0):
        raise ValueError("loss_rate must be in [0.0, 1.0]")
    if mean_burst < 1.0:
        raise ValueError("mean_burst must be >= 1.0")
    if frame_ms <= 0.0:
        raise ValueError("frame_ms must be positive")

    out = np.asarray(audio, dtype=np.float32).copy()
    if out.size == 0 or loss_rate == 0.0:
        return out
    if loss_rate == 1.0:
        out.fill(0.0)
        return out

    q = min(1.0, 1.0 / float(mean_burst))
    p = min(1.0, (float(loss_rate) * q) / (1.0 - float(loss_rate)))

    frame_samples = max(1, int(round(float(sr) * float(frame_ms) / 1000.0)))
    n_samples = int(out.shape[0])
    n_frames = math.ceil(n_samples / frame_samples)

    rng = np.random.default_rng(seed)
    in_bad = bool(rng.random() < loss_rate)
    for frame_idx in range(n_frames):
        if in_bad:
            start = frame_idx * frame_samples
            end = min(n_samples, start + frame_samples)
            out[start:end] = 0.0
            if rng.random() < q:
                in_bad = False
        else:
            if rng.random() < p:
                in_bad = True
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--codec-config", type=Path, default=CODEC_CONFIG)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--codec", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--split", choices=("train", "dev", "test"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--loss-rate", type=float, default=0.0)
    parser.add_argument("--mean-burst", type=float, default=2.5)
    parser.add_argument("--frame-ms", type=float, default=20.0)
    parser.add_argument("--loss-seed", type=int, default=0)
    args = parser.parse_args()
    codec_config_path = args.codec_config.resolve()
    config = json.loads(codec_config_path.read_text(encoding="utf-8"))
    if args.codec not in config["encoders"]:
        parser.error(
            f"Unsupported codec {args.codec!r} for {codec_config_path.name}; "
            f"choose from {', '.join(config['encoders'])}"
        )
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers and limit must be positive")
    if not (0.0 <= args.loss_rate <= 1.0) or args.mean_burst < 1.0 or args.frame_ms <= 0.0:
        parser.error("Invalid Gilbert-Elliott packet loss parameters")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg is required for real codec conversion")
    rows = [json.loads(line) for line in args.input_manifest.read_text(encoding="utf-8").splitlines() if line]
    if args.split is not None:
        rows = [row for row in rows if row["split"] == args.split]
    if args.limit is not None:
        rows = rows[:args.limit]
    if not rows:
        parser.error("No records selected")
    log_path = args.output_manifest.with_suffix(".codec-log.json")
    if args.output_manifest.exists() or log_path.exists():
        parser.error("Choose a new manifest and codec log")
    ffmpeg_version = subprocess.run(
        [ffmpeg, "-version"], check=True, capture_output=True, text=True,
    ).stdout.splitlines()[0]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    settings = config["encoders"][args.codec]
    codec_options = codec_arguments(settings)
    decode_options = codec_arguments(config["pcm"])
    extension = settings["extension"]
    with tempfile.TemporaryDirectory() as temp:
        def convert(item):
            index, row = item
            encoded = Path(temp) / f"{index}{extension}"
            target = args.output_dir / f"{index:08d}.wav"
            pending = target.with_name(f".{index:08d}.part.wav")
            source = audio_path(row["path"], args.input_manifest)
            commands = (
                [ffmpeg, "-v", "error", "-y", "-i", str(source), *codec_options, str(encoded)],
                [ffmpeg, "-v", "error", "-y", "-i", str(encoded), *decode_options, str(pending)],
            )
            try:
                for command in commands:
                    subprocess.run(command, check=True, capture_output=True, text=True)
                if args.loss_rate > 0.0:
                    import soundfile as sf

                    samples, sr = sf.read(str(pending), dtype="float32", always_2d=False)
                    degraded = apply_gilbert_elliott_loss(
                        samples,
                        int(sr),
                        loss_rate=args.loss_rate,
                        mean_burst=args.mean_burst,
                        frame_ms=args.frame_ms,
                        seed=args.loss_seed + index,
                    )
                    sf.write(str(pending), degraded, int(sr), subtype="PCM_16", format="WAV")
                pending.replace(target)
            except subprocess.CalledProcessError as error:
                raise RuntimeError(
                    f"FFmpeg {args.codec} round-trip failed for {source}: {error.stderr.strip()}"
                ) from error
            finally:
                encoded.unlink(missing_ok=True)
                pending.unlink(missing_ok=True)
            return {**row, "path": stored_audio_path(target, args.output_manifest),
                    "channel": f"real_{args.codec}", "codec_protocol": config["version"]}

        with ThreadPoolExecutor(max_workers=args.workers) as workers:
            converted = list(workers.map(convert, enumerate(rows)))

    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.output_manifest.open("x", encoding="utf-8") as handle:
        for row in converted:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    log_payload = {
        "protocol": config["version"],
        "config_sha256": sha256(codec_config_path),
        "ffmpeg_version": ffmpeg_version,
        "channel": args.codec,
        "encoder": settings,
        "decoded_pcm": config["pcm"],
        "encoder_arguments": codec_options,
        "decoder_arguments": decode_options,
        "split_filter": args.split,
        "records": len(converted),
        "input_manifest_sha256": sha256(args.input_manifest),
        "output_manifest_sha256": sha256(args.output_manifest),
    }
    if args.loss_rate > 0.0:
        log_payload["packet_loss"] = {
            "model": "gilbert_elliott",
            "loss_rate": args.loss_rate,
            "mean_burst": args.mean_burst,
            "frame_ms": args.frame_ms,
            "seed": args.loss_seed,
        }
    with log_path.open("x", encoding="utf-8") as handle:
        json.dump(log_payload, handle, indent=2)
        handle.write("\n")
    print(f"Wrote {len(converted)} {args.codec} codec records to {args.output_manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
