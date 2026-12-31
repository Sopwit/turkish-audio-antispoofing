#!/usr/bin/env python3
"""Build shortcut-audited protocol v4 manifests using Common Voice 28.

Key properties of protocol v4:
- Never overwrites v1, v2, or v3 manifests; writes to new output directories.
- Uses Common Voice 28.0 (`commonvoice_28_tr_fixed`) instead of historical CV27,
  paired with Real-TurnTurk as a second independent real source.
- Enforces verified, split-disjoint person identities for real speech and
  excludes FLEURS_TR from speaker-disjoint claims (DATA-02 / DATA-03).
- Includes three synthetic sources (MLAAD, girenit-tts-tr-synthetic,
  Synthetic_Turkish_TTS_Data Parquet) with TTS family-disjoint splits so
  dev and test contain unseen generator families.
- Applies identical preprocessing (16 kHz, mono, PCM_16, RMS -20 dBFS with
  -1 dBFS peak cap) to every selected clip (real and synthetic).
- Matches real and synthetic counts in every 0.5 s duration bin (2.5-8.0 s).
- Preserves truthful `source` labels so metadata shortcut audits stay honest.
- Supports `schema_version=4` accepted by `aasist_protocol.require_clean_development`.
"""

import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

from aasist_protocol import sha256
from project_paths import stored_audio_path
from prepare_turkish_protocol_v3 import (
    BIN_WIDTH,
    FAMILY_SPLIT,
    GIRENIT,
    MAX_DUR,
    MIN_DUR,
    MLAAD,
    MLAAD_FAMILY,
    NUM_BINS,
    TARGET_RMS_DBFS,
    TARGET_SR,
    collect_real_turnturk,
    collect_synthetic_tts_parquet,
    duration_bin,
    normalize_audio,
    probe_duration,
    select_balanced_split,
    write_wav_pcm16,
)
from validate_manifest import ROLES, manifest_rows, speaker_audit

COMMON_VOICE_28 = "commonvoice_28_tr_fixed"
SPLIT_MAP = {"train": "train", "validation": "dev", "dev": "dev", "test": "test"}


def collect_cv28_candidates(cv28_manifest_path, max_cv_per_split=4000, seed=2209):
    """Gather real candidates from the Common Voice 28 archive manifest."""
    rng = random.Random(seed)
    rows = manifest_rows(cv28_manifest_path)

    # Track speaker splits so we never place the same client_id across splits.
    speaker_splits = defaultdict(set)
    by_split = defaultdict(list)
    for row in rows:
        sp = SPLIT_MAP.get(row.get("split"))
        sid = (row.get("speaker_id") or "").strip()
        if sp and sid:
            speaker_splits[sid].add(sp)
            by_split[sp].append(row)

    overlapping_speakers = {sid for sid, sps in speaker_splits.items() if len(sps) > 1}
    real_bins = defaultdict(lambda: defaultdict(list))

    for sp, items in by_split.items():
        rng.shuffle(items)
        checked = 0
        for row in items:
            if checked >= max_cv_per_split:
                break
            sid = (row.get("speaker_id") or "").strip()
            if not sid or sid in overlapping_speakers:
                continue
            ap = Path(os.path.abspath(cv28_manifest_path.parent / row["path"]))
            if not ap.exists():
                continue
            dur = probe_duration(ap)
            if dur is None:
                continue
            b = duration_bin(dur)
            if b is None:
                continue
            checked += 1
            origin_id = hashlib.sha256(f"{COMMON_VOICE_28}/{row['path']}".encode()).hexdigest()
            real_bins[sp][b].append({
                "kind": "wav",
                "source_path": ap,
                "source": COMMON_VOICE_28,
                "generator": COMMON_VOICE_28,
                "family": "real",
                "label": 1,
                "split": sp,
                "scenario": "real",
                "duration_s": dur,
                "duration_bin": b,
                "speaker_roles": {
                    "source": {
                        "id": f"commonvoice_28:{sid}",
                        "kind": "person",
                        "verified": True,
                        "evidence": f"Common Voice 28.0 official TSV client_id ({sp})",
                    },
                    "target": None,
                    "reference": None,
                },
                "groups": {"client_id_group": sid},
                "origin_id": origin_id,
            })
    return real_bins, len(overlapping_speakers)


def collect_synthetic_from_inventory(inventory_path):
    """Gather MLAAD and girenit synthetic candidates from the v2 inventory."""
    rows = manifest_rows(inventory_path)
    syn_by_split_family = defaultdict(list)
    for row in rows:
        source = row.get("source")
        if source == MLAAD:
            gen = row.get("generator")
            fam = MLAAD_FAMILY.get(gen)
            if fam:
                syn_by_split_family[(FAMILY_SPLIT[fam], fam)].append(row)
        elif source == GIRENIT:
            syn_by_split_family[("train", "freya")].append(row)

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
    return syn_bins


def materialize_v4_audio(records, audio_dir, manifest_dir):
    """Write normalized 16 kHz mono PCM_16 WAVs and build schema_version=4 manifest rows."""
    import io
    import shutil
    import subprocess
    import numpy as np
    import soundfile as sf

    ffmpeg = shutil.which("ffmpeg")
    webm_items = defaultdict(list)
    for rec in records:
        if rec["kind"] == "webm_segment":
            webm_items[rec["source_path"]].append(rec)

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
            f"v4|{rec['split']}|{rec['label']}|{rec['source']}|{rec['origin_id']}".encode()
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
            "schema_version": 4,
            "path": stored_audio_path(out_wav, manifest_dir / "turkish_protocol_v4.jsonl"),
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
            "channel": "clean",
        }
        manifest_rows_out.append(row)
    return manifest_rows_out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cv28-manifest", type=Path, required=True)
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

    print("Collecting CV28 real candidates...")
    real_bins, cv28_overlap_speakers = collect_cv28_candidates(
        args.cv28_manifest, max_cv_per_split=args.max_cv_per_split, seed=args.seed
    )
    print(f"CV28 overlapping client_ids excluded: {cv28_overlap_speakers}")

    print("Collecting MLAAD / girenit synthetic candidates from v2 inventory...")
    syn_bins = collect_synthetic_from_inventory(args.inventory_v2)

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
        print(
            f"Selected {sp}: {len(chosen)} clips "
            f"(real={sum(r['label'] == 1 for r in chosen)}, "
            f"fake={sum(r['label'] == 0 for r in chosen)})"
        )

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
    rows = materialize_v4_audio(selected, audio_dir, output_dir)

    manifest_path = output_dir / "turkish_protocol_v4.jsonl"
    with manifest_path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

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
        "schema_version": 4,
        "protocol_id": "turkish_protocol_v4",
        "manifest": manifest_path.name,
        "manifest_sha256": sha256(manifest_path),
        "total_rows": len(rows),
        "cv28_overlapping_client_ids_excluded": cv28_overlap_speakers,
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
            "cv28_manifest": sha256(args.cv28_manifest),
            "inventory_v2": sha256(args.inventory_v2),
        },
    }
    report_path = output_dir / "manifest_validation_v4.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {manifest_path} ({len(rows)} rows)")
    print(f"Wrote {report_path}")
    print("Real-only speaker audit:", real_speaker_audit)
    print("TTS family overlaps:", fam_overlaps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
