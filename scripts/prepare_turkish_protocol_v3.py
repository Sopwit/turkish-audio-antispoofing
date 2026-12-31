#!/usr/bin/env python3
"""Build shortcut-audited protocol v3 manifests with unified 16 kHz preprocessing.

Key properties of protocol v3:
- Never overwrites v1 or v2 manifests; writes to a new output directory.
- Uses two independent real sources (Common Voice 27 + Real-TurnTurk) with
  verified, split-disjoint person identities.
- Excludes FLEURS_TR from speaker-disjoint claims (DATA-02 / DATA-03).
- Includes three synthetic sources (MLAAD, girenit-tts-tr-synthetic,
  Synthetic_Turkish_TTS_Data Parquet) with TTS family-disjoint splits so
  dev and test contain unseen generator families.
- Applies identical preprocessing (16 kHz, mono, PCM_16, RMS -20 dBFS with
  -1 dBFS peak cap) to every selected clip (real and synthetic).
- Matches real and synthetic counts in every 0.5 s duration bin (2.5-8.0 s).
- Preserves truthful `source` labels so metadata shortcut audits stay honest.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from aasist_protocol import sha256
from project_paths import stored_audio_path
from validate_manifest import ROLES, manifest_rows, speaker_audit

TARGET_SR = 16000
TARGET_RMS_DBFS = -20.0
PEAK_CAP_LINEAR = 10.0 ** (-1.0 / 20.0)  # -1 dBFS
MIN_DUR = 2.5
MAX_DUR = 8.0
BIN_WIDTH = 0.5
NUM_BINS = 11  # [2.5,3.0) ... [7.5,8.0]

COMMON_VOICE = "commonvoice_27_tr_fixed"
REAL_TURNTURK = "Real-TurnTurk"
MLAAD = "MLAAD"
GIRENIT = "girenit-tts-tr-synthetic"
SYN_TTS = "Synthetic_Turkish_TTS_Data"

REAL_TURNTURK_SPLIT = {
    "p01": "train", "p06": "train",
    "p03": "dev", "p04": "dev",
    "p02": "test", "p05": "test",
}

MLAAD_FAMILY = {
    "MLAAD/tts_models_multilingual_multi-dataset_xtts_v1.1": "xtts",
    "MLAAD/tts_models_multilingual_multi-dataset_xtts_v2": "xtts",
    "MLAAD/tts_models_tr_common-voice_glow-tts": "glow_tts",
    "MLAAD/FreyaTTS": "freya",
    "MLAAD/tts_models_multilingual_multi-dataset_bark": "bark",
    "MLAAD/OmniVoice": "omnivoice",
    "MLAAD/VoxCPM2": "voxcpm",
}

FAMILY_SPLIT = {
    "xtts": "train",
    "glow_tts": "train",
    "freya": "train",
    "bark": "dev",
    "omnivoice": "test",
    "voxcpm": "test",
}


def duration_bin(duration_s):
    if duration_s < MIN_DUR or duration_s > MAX_DUR:
        return None
    idx = min(int((duration_s - MIN_DUR) / BIN_WIDTH), NUM_BINS - 1)
    lo = MIN_DUR + idx * BIN_WIDTH
    return f"{lo:.1f}-{lo + BIN_WIDTH:.1f}"


def parse_timestamp(ts):
    h, m, s = map(float, ts.split(":"))
    return h * 3600.0 + m * 60.0 + s


def normalize_audio(samples, sr):
    """Convert to mono float32, resample to 16 kHz, RMS-normalize with peak cap."""
    data = np.asarray(samples, dtype=np.float32)
    if data.size == 0:
        raise ValueError("Cannot normalize empty audio array")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != TARGET_SR:
        g = math.gcd(int(sr), TARGET_SR)
        data = resample_poly(data, TARGET_SR // g, int(sr) // g).astype(np.float32)
    rms = float(np.sqrt(np.mean(np.square(data))) + 1e-12)
    target_rms = 10.0 ** (TARGET_RMS_DBFS / 20.0)
    data = data * (target_rms / rms)
    peak = float(np.max(np.abs(data)) + 1e-12)
    if peak > PEAK_CAP_LINEAR:
        data = data * (PEAK_CAP_LINEAR / peak)
    # Quantize to PCM_16 range via soundfile
    data = np.clip(data, -1.0, 1.0)
    actual_rms = float(np.sqrt(np.mean(np.square(data))) + 1e-12)
    actual_dbfs = round(20.0 * math.log10(actual_rms), 2)
    return data, actual_dbfs


def write_wav_pcm16(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), data, TARGET_SR, subtype="PCM_16", format="WAV")


def probe_duration(path):
    try:
        info = sf.info(str(path))
        return info.duration
    except Exception:
        return None


def collect_inventory_candidates(inventory_path, max_cv_per_split=4000, seed=2209):
    """Gather real (CV27) and synthetic (MLAAD, girenit) candidates by split and bin."""
    rng = random.Random(seed)
    rows = manifest_rows(inventory_path)

    cv_by_split = defaultdict(list)
    syn_by_split_family = defaultdict(list)

    for row in rows:
        source = row.get("source")
        if source == COMMON_VOICE:
            sp = row.get("legacy_split")
            if sp in ("train", "dev", "test"):
                cv_by_split[sp].append(row)
        elif source == MLAAD:
            gen = row.get("generator")
            fam = MLAAD_FAMILY.get(gen)
            if fam:
                syn_by_split_family[(FAMILY_SPLIT[fam], fam)].append(row)
        elif source == GIRENIT:
            syn_by_split_family[("train", "freya")].append(row)

    # Cap CV27 scanning for speed while preserving speaker diversity
    real_bins = defaultdict(lambda: defaultdict(list))
    for sp, items in cv_by_split.items():
        rng.shuffle(items)
        checked = 0
        for row in items:
            if checked >= max_cv_per_split:
                break
            ap = Path(os.path.abspath(inventory_path.parent / row["path"]))
            if not ap.exists():
                continue
            dur = probe_duration(ap)
            if dur is None:
                continue
            b = duration_bin(dur)
            if b is None:
                continue
            checked += 1
            sr_info = (row.get("speaker_roles") or {}).get("source") or {}
            if not (sr_info.get("verified") is True and sr_info.get("id")):
                continue
            real_bins[sp][b].append({
                "kind": "wav",
                "source_path": ap,
                "source": COMMON_VOICE,
                "generator": COMMON_VOICE,
                "family": "real",
                "label": 1,
                "split": sp,
                "scenario": "real",
                "duration_s": dur,
                "duration_bin": b,
                "speaker_roles": row["speaker_roles"],
                "groups": {},
                "origin_id": row["clip_id"],
            })

    syn_bins = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for (sp, fam), items in syn_by_split_family.items():
        for row in items:
            ap = Path(os.path.abspath(inventory_path.parent / row["path"]))
            if not ap.exists():
                continue
            dur = probe_duration(ap)
            if dur is None:
                continue
            b = duration_bin(dur)
            if b is None:
                continue
            syn_bins[sp][fam][b].append({
                "kind": "wav",
                "source_path": ap,
                "source": row["source"],
                "generator": row.get("generator") or row["source"],
                "family": fam,
                "label": 0,
                "split": sp,
                "scenario": "tts_unverified",
                "duration_s": dur,
                "duration_bin": b,
                "speaker_roles": dict.fromkeys(ROLES),
                "groups": row.get("groups") or {"producer_group": row.get("generator") or row["source"]},
                "origin_id": row["clip_id"],
            })
    return real_bins, syn_bins


def collect_real_turnturk(raw_dir):
    """Collect Real-TurnTurk segment candidates mapped to verified speaker-disjoint splits."""
    rtt_bins = defaultdict(lambda: defaultdict(list))
    for table in sorted(raw_dir.glob("rec*/*__text.csv")):
        if table.name.startswith("."):
            continue
        channels = {
            p.stem.rsplit("_", 1)[1]: p
            for p in table.parent.glob("*.webm")
            if not p.name.startswith(".")
        }
        with table.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                speaker = row.get("speaker", "").strip()
                sp = REAL_TURNTURK_SPLIT.get(speaker)
                if not sp or speaker not in channels or not row.get("text", "").strip():
                    continue
                start = parse_timestamp(row["start_time"])
                end = parse_timestamp(row["end_time"])
                dur = end - start
                b = duration_bin(dur)
                if b is None:
                    continue
                webm_path = channels[speaker]
                origin_id = hashlib.sha256(
                    f"Real-TurnTurk/{webm_path.name}/{start:.3f}/{end:.3f}".encode()
                ).hexdigest()
                rtt_bins[sp][b].append({
                    "kind": "webm_segment",
                    "source_path": webm_path,
                    "start_s": start,
                    "end_s": end,
                    "source": REAL_TURNTURK,
                    "generator": REAL_TURNTURK,
                    "family": "real",
                    "label": 1,
                    "split": sp,
                    "scenario": "real",
                    "duration_s": dur,
                    "duration_bin": b,
                    "speaker_roles": {
                        "source": {
                            "id": f"real_turnturk:{speaker}",
                            "kind": "person",
                            "verified": True,
                            "evidence": f"Real-TurnTurk channel-isolated participant {speaker} ({table.parent.name})",
                        },
                        "target": None,
                        "reference": None,
                    },
                    "groups": {"session": table.parent.name},
                    "origin_id": origin_id,
                })
    return rtt_bins


def collect_synthetic_tts_parquet(parquet_dir, per_speaker_limit=150, seed=2209):
    """Collect a balanced sample of Synthetic_Turkish_TTS_Data rows from parquet shards."""
    import pyarrow.parquet as pq

    rng = random.Random(seed)
    by_bin = defaultdict(list)
    speaker_counts = Counter()

    shards = sorted(parquet_dir.rglob("train-*.parquet"))
    if not shards:
        return by_bin

    for shard in shards:
        pf = pq.ParquetFile(shard)
        # Read metadata columns first to avoid loading all audio bytes needlessly
        meta = pf.read(columns=["source", "sample_rate", "speaker"])
        speakers = meta["speaker"].to_pylist()
        domains = meta["source"].to_pylist()
        indices = list(range(len(speakers)))
        rng.shuffle(indices)
        # Take a subset of rows from this shard per speaker
        keep_by_row = []
        for idx in indices:
            spk = speakers[idx]
            if speaker_counts[spk] >= per_speaker_limit * 2:
                continue
            keep_by_row.append(idx)
            speaker_counts[spk] += 1
        if not keep_by_row:
            continue
        keep_set = set(keep_by_row)
        tbl = pf.read(columns=["audio", "speaker", "source", "sample_rate"])
        audio_col = tbl["audio"].to_pylist()
        spk_col = tbl["speaker"].to_pylist()
        dom_col = tbl["source"].to_pylist()
        for idx in keep_by_row:
            if idx not in keep_set:
                continue
            item = audio_col[idx]
            raw_bytes = item.get("bytes") if isinstance(item, dict) else None
            if not raw_bytes:
                continue
            try:
                info = sf.info(io.BytesIO(raw_bytes))
            except Exception:
                continue
            b = duration_bin(info.duration)
            if b is None:
                continue
            spk = spk_col[idx]
            dom = dom_col[idx]
            origin_id = hashlib.sha256(
                f"{SYN_TTS}/{shard.name}/{idx}/{spk}/{dom}".encode()
            ).hexdigest()
            by_bin[b].append({
                "kind": "parquet_bytes",
                "raw_bytes": raw_bytes,
                "source": SYN_TTS,
                "generator": f"{SYN_TTS}/FreyaAI",
                "family": "freya",
                "label": 0,
                "split": "train",
                "scenario": "tts_unverified",
                "duration_s": info.duration,
                "duration_bin": b,
                "speaker_roles": dict.fromkeys(ROLES),
                "groups": {"producer_group": f"{SYN_TTS}/FreyaAI", "tts_speaker": spk, "domain": dom},
                "origin_id": origin_id,
            })
    return by_bin


def select_balanced_split(split, target_per_bin, cv_bins, rtt_bins, syn_fam_bins, seed=2209):
    """Select real and synthetic candidates with exact per-bin duration matching."""
    rng = random.Random(seed)
    all_bins = [f"{MIN_DUR + i * BIN_WIDTH:.1f}-{MIN_DUR + (i + 1) * BIN_WIDTH:.1f}" for i in range(NUM_BINS)]
    selected_real = []
    selected_syn = []

    families = sorted(syn_fam_bins.keys())
    for b in all_bins:
        cv_pool = list(cv_bins.get(b, []))
        rtt_pool = list(rtt_bins.get(b, []))
        rng.shuffle(cv_pool)
        rng.shuffle(rtt_pool)

        # Gather synthetic pool round-robin across families & sources in this split/bin
        fam_pools = {}
        for fam in families:
            # Group by source inside each family so freya gets MLAAD, girenit, AND Synthetic_Turkish_TTS_Data
            src_groups = defaultdict(list)
            for item in syn_fam_bins[fam].get(b, []):
                src_groups[item["source"]].append(item)
            for lst in src_groups.values():
                rng.shuffle(lst)
            merged = []
            keys = sorted(src_groups.keys())
            while any(src_groups[k] for k in keys):
                for k in keys:
                    if src_groups[k]:
                        merged.append(src_groups[k].pop())
            fam_pools[fam] = merged

        syn_available = sum(len(v) for v in fam_pools.values())
        real_available = len(cv_pool) + len(rtt_pool)
        k = min(target_per_bin, real_available, syn_available)
        if k <= 0:
            continue

        # Allocate up to ~40% of real budget from Real-TurnTurk (independent real source)
        rtt_take = min(len(rtt_pool), max(1, round(k * 0.4)) if rtt_pool else 0)
        cv_take = k - rtt_take
        if cv_take > len(cv_pool):
            short = cv_take - len(cv_pool)
            cv_take = len(cv_pool)
            rtt_take = min(len(rtt_pool), rtt_take + short)
        chosen_real = rtt_pool[:rtt_take] + cv_pool[:cv_take]

        # Allocate synthetic round-robin across families
        chosen_syn = []
        while len(chosen_syn) < k and any(fam_pools[f] for f in families):
            for fam in families:
                if len(chosen_syn) >= k:
                    break
                if fam_pools[fam]:
                    chosen_syn.append(fam_pools[fam].pop(0))

        # Ensure exact 1:1 count in this bin
        pair_n = min(len(chosen_real), len(chosen_syn))
        selected_real.extend(chosen_real[:pair_n])
        selected_syn.extend(chosen_syn[:pair_n])

    return selected_real + selected_syn


def materialize_audio(records, audio_dir, manifest_dir):
    """Write normalized 16 kHz mono PCM_16 WAVs and build final manifest rows."""
    ffmpeg = shutil.which("ffmpeg")
    webm_items = defaultdict(list)
    for rec in records:
        if rec["kind"] == "webm_segment":
            webm_items[rec["source_path"]].append(rec)

    # Decode each required webm once
    decoded_webm = {}
    if webm_items:
        if not ffmpeg:
            raise RuntimeError("FFmpeg is required to extract Real-TurnTurk webm segments")
        for webm_path in sorted(webm_items.keys()):
            proc = subprocess.run(
                [ffmpeg, "-v", "error", "-i", str(webm_path), "-ac", "1", "-ar", str(TARGET_SR),
                 "-f", "s16le", "-"],
                capture_output=True,
                check=True,
            )
            pcm = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
            decoded_webm[webm_path] = pcm

    manifest_rows_out = []
    for rec in records:
        clip_id = hashlib.sha256(
            f"v3|{rec['split']}|{rec['label']}|{rec['source']}|{rec['origin_id']}".encode()
        ).hexdigest()
        rel_sub = Path(rec["split"]) / ("real" if rec["label"] == 1 else "fake") / f"{clip_id}.wav"
        out_wav = audio_dir / rel_sub

        if rec["kind"] == "wav":
            samples, sr = sf.read(str(rec["source_path"]), dtype="float32", always_2d=False)
        elif rec["kind"] == "parquet_bytes":
            samples, sr = sf.read(io.BytesIO(rec["raw_bytes"]), dtype="float32", always_2d=False)
        elif rec["kind"] == "webm_segment":
            pcm = decoded_webm[rec["source_path"]]
            i0 = max(0, round(rec["start_s"] * TARGET_SR))
            i1 = min(len(pcm), round(rec["end_s"] * TARGET_SR))
            samples = pcm[i0:i1]
            if len(samples) == 0:
                raise ValueError(
                    f"Empty webm segment extracted from {rec['source_path']} "
                    f"({rec['start_s']:.3f}s..{rec['end_s']:.3f}s, decoded_samples={len(pcm)})"
                )
            sr = TARGET_SR
        else:
            raise ValueError(f"Unknown record kind: {rec['kind']}")

        norm, rms_dbfs = normalize_audio(samples, sr)
        write_wav_pcm16(out_wav, norm)
        actual_dur = round(len(norm) / TARGET_SR, 4)

        row = {
            "schema_version": 3,
            "path": stored_audio_path(out_wav, manifest_dir / "turkish_protocol_v3.jsonl"),
            "clip_id": clip_id,
            "split": rec["split"],
            "label": rec["label"],
            "source": rec["source"],
            "generator": rec["generator"],
            "family": rec["family"],
            "scenario": rec["scenario"],
            "speaker_roles": rec["speaker_roles"],
            "groups": rec["groups"],
            "duration_s": actual_dur,
            "duration_bin": rec["duration_bin"],
            "sample_rate": TARGET_SR,
            "subtype": "PCM_16",
            "channels": 1,
            "rms_dbfs": rms_dbfs,
        }
        manifest_rows_out.append(row)
    return manifest_rows_out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory-v2", type=Path, required=True)
    parser.add_argument("--real-turnturk-dir", type=Path, required=True)
    parser.add_argument("--synthetic-tts-dir", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-per-bin", type=int, default=100)
    parser.add_argument("--dev-per-bin", type=int, default=40)
    parser.add_argument("--test-per-bin", type=int, default=60)
    parser.add_argument("--max-cv-per-split", type=int, default=3500)
    parser.add_argument("--syn-tts-per-speaker", type=int, default=120)
    parser.add_argument("--seed", type=int, default=2209)
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    audio_dir = args.audio_dir.resolve()
    if output_dir.exists() or audio_dir.exists():
        parser.error("Use new output-dir and audio-dir paths (never overwrite existing protocols)")

    print("Collecting CV27 / MLAAD / girenit candidates from v2 inventory...")
    real_bins, syn_bins = collect_inventory_candidates(
        args.inventory_v2, max_cv_per_split=args.max_cv_per_split, seed=args.seed
    )
    print("Collecting Real-TurnTurk candidates...")
    rtt_bins = collect_real_turnturk(args.real_turnturk_dir)
    print("Collecting Synthetic_Turkish_TTS_Data Parquet candidates...")
    syn_tts_bins = collect_synthetic_tts_parquet(
        args.synthetic_tts_dir, per_speaker_limit=args.syn_tts_per_speaker, seed=args.seed
    )
    for b, items in syn_tts_bins.items():
        syn_bins["train"]["freya"][b].extend(items)

    targets = {
        "train": args.train_per_bin,
        "dev": args.dev_per_bin,
        "test": args.test_per_bin,
    }
    selected = []
    for sp, per_bin in targets.items():
        chosen = select_balanced_split(
            sp, per_bin, real_bins[sp], rtt_bins[sp], syn_bins[sp], seed=args.seed
        )
        selected.extend(chosen)
        print(f"Selected {sp}: {len(chosen)} clips (real={sum(r['label']==1 for r in chosen)}, fake={sum(r['label']==0 for r in chosen)})")

    for sp in ("train", "dev", "test"):
        sp_labels = {r["label"] for r in selected if r["split"] == sp}
        if sp_labels != {0, 1}:
            raise SystemExit(
                f"Sanity check failed: split {sp!r} must be non-empty and contain both classes "
                f"{{0, 1}}, found {sorted(sp_labels)}"
            )

    print("Materializing unified 16 kHz mono PCM_16 RMS-normalized WAVs...")
    audio_dir.mkdir(parents=True, exist_ok=False)
    output_dir.mkdir(parents=True, exist_ok=False)
    rows = materialize_audio(selected, audio_dir, output_dir)

    manifest_path = output_dir / "turkish_protocol_v3.jsonl"
    with manifest_path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Audits
    real_rows = [r for r in rows if r["label"] == 1]
    real_speaker_audit = speaker_audit(real_rows)
    full_speaker_audit = speaker_audit(rows)

    fam_by_split = {
        sp: sorted({r["family"] for r in rows if r["label"] == 0 and r["split"] == sp})
        for sp in ("train", "dev", "test")
    }
    fam_overlaps = {
        "train_dev": sorted(set(fam_by_split["train"]) & set(fam_by_split["dev"])),
        "train_test": sorted(set(fam_by_split["train"]) & set(fam_by_split["test"])),
        "dev_test": sorted(set(fam_by_split["dev"]) & set(fam_by_split["test"])),
    }

    bin_balance = {}
    for sp in ("train", "dev", "test"):
        c_real = Counter(r["duration_bin"] for r in rows if r["split"] == sp and r["label"] == 1)
        c_fake = Counter(r["duration_bin"] for r in rows if r["split"] == sp and r["label"] == 0)
        bin_balance[sp] = {
            "exact_match": c_real == c_fake,
            "real": dict(sorted(c_real.items())),
            "fake": dict(sorted(c_fake.items())),
        }

    report = {
        "schema_version": 3,
        "protocol_id": "turkish_protocol_v3",
        "manifest": manifest_path.name,
        "manifest_sha256": sha256(manifest_path),
        "total_rows": len(rows),
        "preprocessing": {
            "sample_rate": TARGET_SR,
            "channels": 1,
            "subtype": "PCM_16",
            "rms_target_dbfs": TARGET_RMS_DBFS,
            "peak_cap_dbfs": -1.0,
        },
        "splits": {
            sp: {
                "total": sum(r["split"] == sp for r in rows),
                "labels": dict(Counter(r["label"] for r in rows if r["split"] == sp)),
                "sources": dict(Counter(r["source"] for r in rows if r["split"] == sp)),
                "families": dict(Counter(r["family"] for r in rows if r["split"] == sp)),
                "generators": dict(Counter(r["generator"] for r in rows if r["split"] == sp)),
            }
            for sp in ("train", "dev", "test")
        },
        "fleurs_included": any(r["source"] == "FLEURS_TR" for r in rows),
        "tts_family_by_split": fam_by_split,
        "tts_family_overlaps": fam_overlaps,
        "duration_bin_balance": bin_balance,
        "speaker_audit_real_only": real_speaker_audit,
        "speaker_audit_full_manifest": full_speaker_audit,
        "inputs_sha256": {
            "inventory_v2": sha256(args.inventory_v2),
        },
    }
    report_path = output_dir / "manifest_validation_v3.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {manifest_path} ({len(rows)} rows)")
    print(f"Wrote {report_path}")
    print("Real-only speaker audit:", real_speaker_audit)
    print("TTS family overlaps:", fam_overlaps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
