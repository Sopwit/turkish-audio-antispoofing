#!/usr/bin/env python3
"""Build shortcut-hardened, speaker-diversified Protocol v6 manifests.

Orchestrates `protocol_core.py` with `scripts/config/protocol-v6.json`:
- Re-partitions Common Voice 28 speakers across train/dev/test with zero overlap.
- Keeps Real-TurnTurk and FLEURS_TR 100% external (never included in train/dev/test).
- Includes Synthetic_Turkish_TTS_Data in train (`family: "freya"`) via two-pass
  stratified row-group Parquet reading alongside MLAAD and girenit synthetic clips.
- Applies identical VAD silence trimming, comfort noise, 7.2 kHz zero-phase LPF,
  and -20 dBFS RMS / -1 dBFS peak-cap normalization to every clip.
- Never overwrites existing manifests, reports, or audio directories.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from aasist_protocol import sha256
from project_paths import stored_audio_path
from protocol_core import (
    ROLES,
    collect_synthetic_tts_parquet_stratified,
    duration_bin,
    preprocess_waveform,
    probe_duration,
    repartition_cv_speakers,
    select_speaker_capped_balanced,
    session_audit,
    speaker_concentration_metrics,
    write_wav_pcm16,
)
from validate_manifest import manifest_rows, speaker_audit

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config/protocol-v6.json"


def load_protocol_config(config_path: Path) -> dict[str, Any]:
    return json.loads(config_path.read_text(encoding="utf-8"))


def collect_cv28_repartitioned_candidates(
    cv28_manifest_path: Path,
    config: dict[str, Any],
    *,
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    """Re-partition CV28 speakers across splits and probe eligible duration bins."""
    raw_rows = manifest_rows(cv28_manifest_path)
    repart_cfg = config["real_sources"]["development"]["repartition"]
    source_name = config["real_sources"]["development"]["source"]
    grid = config["duration_grid"]

    repartitioned = repartition_cv_speakers(
        raw_rows,
        seed=seed,
        train_ratio=float(repart_cfg["train_ratio"]),
        dev_ratio=float(repart_cfg["dev_ratio"]),
    )

    pools: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in repartitioned:
        sp = row["split"]
        sid = (row.get("speaker_id") or row.get("client_id") or "").strip()
        if not sid:
            continue
        ap = Path(os.path.abspath(cv28_manifest_path.parent / row["path"]))
        if not ap.exists():
            continue
        dur = probe_duration(ap)
        if dur is None:
            continue
        b = duration_bin(
            dur,
            min_dur=float(grid["min_dur"]),
            max_dur=float(grid["max_dur"]),
            bin_width=float(grid["bin_width"]),
        )
        if b is None:
            continue
        origin_id = hashlib.sha256(f"{source_name}/{row['path']}".encode()).hexdigest()
        pools[sp].append({
            "kind": "wav",
            "source_path": ap,
            "source": source_name,
            "generator": source_name,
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
                    "evidence": f"Common Voice 28.0 verified client_id repartitioned ({sp})",
                },
                "target": None,
                "reference": None,
            },
            "groups": {"client_id_group": sid},
            "origin_id": origin_id,
        })
    return pools


def collect_inventory_synthetic_candidates(
    inventory_path: Path,
    config: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Collect MLAAD and girenit synthetic candidates mapped to family-disjoint splits."""
    rows = manifest_rows(inventory_path)
    syn_cfg = config["synthetic_sources"]
    mlaad_map = syn_cfg["mlaad_family_map"]
    family_split = syn_cfg["family_split"]
    girenit_source = syn_cfg["girenit_source"]
    girenit_family = syn_cfg["girenit_family"]
    girenit_split = syn_cfg["girenit_split"]
    grid = config["duration_grid"]

    pools: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        source = row.get("source")
        if source == "MLAAD":
            gen = row.get("generator")
            fam = mlaad_map.get(gen)
            if not fam:
                continue
            sp = family_split[fam]
        elif source == girenit_source:
            fam = girenit_family
            sp = girenit_split
        else:
            continue

        ap = Path(os.path.abspath(inventory_path.parent / row["path"]))
        if not ap.exists():
            continue
        dur = probe_duration(ap)
        if dur is None:
            continue
        b = duration_bin(
            dur,
            min_dur=float(grid["min_dur"]),
            max_dur=float(grid["max_dur"]),
            bin_width=float(grid["bin_width"]),
        )
        if b is None:
            continue
        pools[sp].append({
            "kind": "wav",
            "source_path": ap,
            "source": source,
            "generator": row.get("generator") or source,
            "family": fam,
            "label": 0,
            "split": sp,
            "scenario": "tts_unverified",
            "duration_s": dur,
            "duration_bin": b,
            "speaker_roles": dict.fromkeys(ROLES),
            "groups": row.get("groups") or {"producer_group": row.get("generator") or source},
            "origin_id": row["clip_id"],
        })
    return pools


def materialize_v6_audio(
    records: list[dict[str, Any]],
    audio_dir: Path,
    manifest_path: Path,
    config: dict[str, Any],
    *,
    seed: int,
) -> list[dict[str, Any]]:
    """Apply Protocol v6 preprocessing to every clip and write 16 kHz mono PCM_16 WAVs."""
    import soundfile as sf

    prep = config["preprocessing"]
    target_sr = int(prep["sample_rate"])
    target_rms_dbfs = float(prep["rms_target_dbfs"])
    peak_cap_dbfs = float(prep["peak_cap_dbfs"])
    top_db = float(prep["vad_trim"]["top_db"])
    margin_range = (
        float(prep["vad_trim"]["margin_s_range"][0]),
        float(prep["vad_trim"]["margin_s_range"][1]),
    )
    noise_range = (
        float(prep["comfort_noise"]["noise_dbfs_range"][0]),
        float(prep["comfort_noise"]["noise_dbfs_range"][1]),
    )
    cutoff_hz = float(prep["lowpass_7k"]["cutoff_hz"])
    lpf_order = int(prep["lowpass_7k"]["order"])
    schema_version = int(config["schema_version"])

    manifest_rows_out: list[dict[str, Any]] = []
    for rec in records:
        clip_id = hashlib.sha256(
            f"v6|{rec['split']}|{rec['label']}|{rec['source']}|{rec['origin_id']}".encode()
        ).hexdigest()
        clip_seed = int(hashlib.sha256(f"{seed}|{clip_id}".encode()).hexdigest()[:8], 16)
        rel_sub = Path(rec["split"]) / ("real" if rec["label"] == 1 else "fake") / f"{clip_id}.wav"
        out_wav = audio_dir / rel_sub

        if rec["kind"] == "wav":
            samples, sr = sf.read(str(rec["source_path"]), dtype="float32", always_2d=False)
        elif rec["kind"] == "parquet_bytes":
            samples, sr = sf.read(io.BytesIO(rec["raw_bytes"]), dtype="float32", always_2d=False)
        else:
            raise ValueError(f"Unsupported record kind for protocol v6: {rec['kind']}")

        processed, rms_dbfs = preprocess_waveform(
            samples,
            int(sr),
            rng_seed=clip_seed,
            target_sr=target_sr,
            target_rms_dbfs=target_rms_dbfs,
            peak_cap_dbfs=peak_cap_dbfs,
            top_db=top_db,
            margin_s_range=margin_range,
            noise_dbfs_range=noise_range,
            cutoff_hz=cutoff_hz,
            lpf_order=lpf_order,
        )
        write_wav_pcm16(out_wav, processed, sr=target_sr)
        actual_dur = round(len(processed) / float(target_sr), 4)

        manifest_rows_out.append({
            "schema_version": schema_version,
            "path": stored_audio_path(out_wav, manifest_path),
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
            "sample_rate": target_sr,
            "subtype": "PCM_16",
            "channels": 1,
            "rms_dbfs": rms_dbfs,
            "channel": "clean",
        })
    return manifest_rows_out


def build_validation_report(
    rows: list[dict[str, Any]],
    manifest_path: Path,
    config_path: Path,
    config: dict[str, Any],
    *,
    cv28_manifest: Path,
    inventory_v2: Path,
    seed: int,
) -> dict[str, Any]:
    """Generate the comprehensive Protocol v6 validation and audit report."""
    real_rows = [r for r in rows if r["label"] == 1]
    real_speaker_audit = speaker_audit(real_rows)
    full_speaker_audit = speaker_audit(rows)
    sess_audit = session_audit(rows)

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
    speaker_concentration = {}
    for sp in ("train", "dev", "test"):
        c_real = Counter(r["duration_bin"] for r in rows if r["split"] == sp and r["label"] == 1)
        c_fake = Counter(r["duration_bin"] for r in rows if r["split"] == sp and r["label"] == 0)
        bin_balance[sp] = {
            "exact_match": c_real == c_fake,
            "real": dict(sorted(c_real.items())),
            "fake": dict(sorted(c_fake.items())),
        }
        sp_real = [r for r in rows if r["split"] == sp and r["label"] == 1]
        speaker_concentration[sp] = speaker_concentration_metrics(sp_real)

    excluded_sources = set(config["real_sources"]["excluded_from_development"])
    excluded_present = sorted({r["source"] for r in rows if r["source"] in excluded_sources})

    return {
        "schema_version": int(config["schema_version"]),
        "protocol_id": config["protocol_id"],
        "seed": seed,
        "manifest": manifest_path.name,
        "manifest_sha256": sha256(manifest_path),
        "config_sha256": sha256(config_path),
        "total_rows": len(rows),
        "preprocessing": config["preprocessing"],
        "duration_grid": config["duration_grid"],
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
        "real_turnturk_included": any(r["source"] == "Real-TurnTurk" for r in rows),
        "excluded_sources_present": excluded_present,
        "tts_family_by_split": fam_by_split,
        "tts_family_overlaps": fam_overlaps,
        "duration_bin_balance": bin_balance,
        "speaker_concentration_real": speaker_concentration,
        "speaker_audit_real_only": real_speaker_audit,
        "speaker_audit_full_manifest": full_speaker_audit,
        "session_audit": sess_audit,
        "inputs_sha256": {
            "cv28_manifest": sha256(cv28_manifest),
            "inventory_v2": sha256(inventory_v2),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--cv28-manifest", type=Path, required=True)
    parser.add_argument("--inventory-v2", type=Path, required=True)
    parser.add_argument("--tts-parquet-dir", type=Path, default=None)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config_path = args.config.resolve()
    config = load_protocol_config(config_path)
    seed = int(config["seed"]) if args.seed is None else int(args.seed)

    audio_dir = args.audio_dir.resolve()
    manifest_path = args.manifest.resolve()
    report_path = args.report.resolve()

    if manifest_path.exists() or report_path.exists() or audio_dir.exists():
        parser.error("Use new --manifest, --report, and --audio-dir paths (never overwrite existing outputs)")

    print("Collecting and re-partitioning CV28 real candidates...")
    real_pools = collect_cv28_repartitioned_candidates(args.cv28_manifest, config, seed=seed)

    print("Collecting MLAAD / girenit synthetic candidates from inventory...")
    syn_pools = collect_inventory_synthetic_candidates(args.inventory_v2, config)

    if args.tts_parquet_dir is not None:
        parquet_cfg = config["synthetic_sources"]["parquet_tts"]
        grid = config["duration_grid"]
        print("Collecting Synthetic_Turkish_TTS_Data Parquet candidates (two-pass stratified)...")
        tts_bins = collect_synthetic_tts_parquet_stratified(
            args.tts_parquet_dir,
            per_speaker_limit=int(parquet_cfg["per_speaker_limit"]),
            min_dur=float(grid["min_dur"]),
            max_dur=float(grid["max_dur"]),
            seed=seed,
        )
        for items in tts_bins.values():
            syn_pools[parquet_cfg["split"]].extend(items)

    sampling_cfg = config["sampling"]
    selected: list[dict[str, Any]] = []
    for offset, sp in enumerate(("train", "dev", "test")):
        per_speaker_cap = int(sampling_cfg["per_speaker_cap"][sp])
        target_per_bin = int(sampling_cfg["target_per_bin"][sp])
        chosen = select_speaker_capped_balanced(
            real_pools[sp],
            syn_pools[sp],
            per_speaker_cap=per_speaker_cap,
            target_per_bin=target_per_bin,
            seed=seed + offset,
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
                f"Sanity check failed: split {sp!r} must contain both classes {{0, 1}}, found {sorted(sp_labels)}"
            )

    excluded_sources = set(config["real_sources"]["excluded_from_development"])
    if any(r["source"] in excluded_sources for r in selected):
        raise SystemExit("Sanity check failed: excluded external holdout source entered development split")

    print("Materializing Protocol v6 16 kHz mono PCM_16 preprocessed WAVs...")
    audio_dir.mkdir(parents=True, exist_ok=False)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    rows = materialize_v6_audio(selected, audio_dir, manifest_path, config, seed=seed)

    with manifest_path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = build_validation_report(
        rows,
        manifest_path,
        config_path,
        config,
        cv28_manifest=args.cv28_manifest,
        inventory_v2=args.inventory_v2,
        seed=seed,
    )
    if not report["session_audit"]["passed"]:
        raise SystemExit(f"Session/speaker disjointness audit failed: {report['session_audit']}")

    with report_path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(f"Wrote {manifest_path} ({len(rows)} rows)")
    print(f"Wrote {report_path}")
    print("Real-only speaker audit:", report["speaker_audit_real_only"])
    print("Session audit:", report["session_audit"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
