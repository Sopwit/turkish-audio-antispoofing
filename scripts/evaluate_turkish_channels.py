#!/usr/bin/env python3
"""Measure a fixed checkpoint on the same Turkish test clips in multiple channels."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from math import isfinite

import numpy as np
import torch
from sklearn.metrics import roc_curve
from torch.utils.data import DataLoader

from aasist_protocol import config_fingerprint, experiment_settings, require_clean_development, sha256, verify_initial_weights
from metrics import brier_score, classification_metrics, expected_calibration_error, min_dcf
from project_paths import audio_path
from reproducibility import git_commit_info, portable_path, write_gzip_deterministic
from train_turkish import TurkishAudioDataset, build_model, collate_multicrop, load_manifest


LOCK_VERSION = "genuine-softmax-threshold-v1"
LOCK_VERSION_LLR = "genuine-llr-threshold-v1"


def lock_version_for_mode(score_mode: str) -> str:
    if score_mode == "softmax":
        return LOCK_VERSION
    if score_mode == "llr":
        return LOCK_VERSION_LLR
    raise ValueError(f"Unsupported score_mode: {score_mode!r}")


def _speaker_key(row: dict):
    source = (row.get("speaker_roles") or {}).get("source") or {}
    if source.get("verified") is True and source.get("id"):
        return source.get("id")
    return row.get("speaker_id")


def _resolve_seed(weights_path: Path, explicit_seed: int | None) -> int | None:
    if explicit_seed is not None:
        return explicit_seed
    metrics_path = weights_path.parent / "metrics.json"
    if metrics_path.is_file():
        try:
            run = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        seed = run.get("seed")
        if type(seed) is int:
            return seed
    return None


def parse_channel_spec(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"Channel argument must use NAME=PATH format: {spec!r}")
    name, raw_path = spec.split("=", 1)
    name = name.strip()
    raw_path = raw_path.strip()
    if not name or not raw_path:
        raise ValueError(f"Channel argument requires non-empty NAME and PATH: {spec!r}")
    if name == "clean":
        raise ValueError("Channel name 'clean' is reserved for the base manifest")
    return name, Path(raw_path)


def score(model, rows, samples, batch_size, device, score_mode="softmax", multi_crop=False):
    if score_mode not in ("softmax", "llr"):
        raise ValueError(f"Unsupported score_mode: {score_mode!r}")
    dataset = TurkishAudioDataset(rows, samples, training=False, multi_crop=multi_crop)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=collate_multicrop if multi_crop else None,
    )
    scores = []
    with torch.inference_mode():
        for batch in loader:
            if multi_crop:
                flat_audio, crop_counts, _ = batch
                if flat_audio.size(0) > batch_size:
                    logit_parts = []
                    for start in range(0, flat_audio.size(0), batch_size):
                        chunk = flat_audio[start:start + batch_size].to(device)
                        _, chunk_logits = model(chunk)
                        logit_parts.append(chunk_logits)
                    flat_logits = torch.cat(logit_parts, dim=0)
                else:
                    _, flat_logits = model(flat_audio.to(device))
                logits = torch.stack(
                    [clip_logits.mean(dim=0) for clip_logits in torch.split(flat_logits, crop_counts, dim=0)],
                    dim=0,
                )
            else:
                audio, _ = batch
                _, logits = model(audio.to(device))
            if score_mode == "llr":
                batch_scores = logits[:, 1] - logits[:, 0]
            else:
                batch_scores = torch.softmax(logits, dim=1)[:, 1]
            scores.extend(batch_scores.cpu().tolist())
    return scores


def _score_rows(model, rows, samples, batch_size, device, score_mode, multi_crop):
    if multi_crop:
        return score(model, rows, samples, batch_size, device, score_mode, multi_crop=True)
    return score(model, rows, samples, batch_size, device, score_mode)


def paired_rows(path, clean, expected_channel):
    allowed = {expected_channel} if isinstance(expected_channel, str) else set(expected_channel)
    seen_channel = None
    rows = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            key = row.get("clip_id")
            row_channel = row.get("channel")
            if row.get("split") != "test" or key in rows or row_channel not in allowed:
                raise ValueError(f"Invalid or duplicated test record in {path}")
            if seen_channel is None:
                seen_channel = row_channel
            elif row_channel != seen_channel:
                raise ValueError(f"Mixed channel values in {path}: {seen_channel!r} vs {row_channel!r}")
            row["path"] = str(audio_path(row["path"], path))
            rows[key] = row
    keys = [row["clip_id"] for row in clean]
    if set(keys) != rows.keys() or len(keys) != len(rows):
        raise ValueError(f"Test clip IDs differ in {path}")
    for expected in clean:
        actual = rows[expected["clip_id"]]
        for field in ("label", "source", "generator", "family", "speaker_id", "speaker_roles", "groups", "scenario"):
            if actual.get(field) != expected.get(field):
                raise ValueError(f"Mismatched {field} for clip {expected['clip_id']} in {path}")
    return [rows[key] for key in keys]


def metrics(rows, scores, threshold, score_mode="softmax"):
    labels = [row["label"] for row in rows]
    result = classification_metrics(labels, scores, threshold)
    false_alarms = defaultdict(list)
    misses = defaultdict(list)
    for row, genuine_score in zip(rows, scores, strict=True):
        if row["label"] == 1:
            speaker = _speaker_key(row)
            if speaker:
                false_alarms[speaker].append(genuine_score < threshold)
        else:
            misses[row.get("family") or row.get("generator") or "unknown"].append(genuine_score >= threshold)
    tn, fp, fn, tp = np.ravel(result["confusion_matrix"])
    result.update({
        "records": len(rows),
        "false_alarm_on_real": float(fn / (fn + tp)),
        "missed_synthetic": float(fp / (fp + tn)),
        "speaker_macro_false_alarm": (
            float(np.mean([np.mean(items) for items in false_alarms.values()]))
            if false_alarms and sum(map(len, false_alarms.values())) == fn + tp else None
        ),
        "synthetic_families": {
            family: {"records": len(items), "missed_synthetic": float(np.mean(items))}
            for family, items in sorted(misses.items())
        },
        "min_dcf_symmetric": min_dcf(labels, scores, p_spoof=0.5, c_miss=1.0, c_fa=1.0),
        "min_dcf_callcenter": min_dcf(labels, scores, p_spoof=0.05, c_miss=10.0, c_fa=1.0),
    })
    if score_mode == "softmax":
        result["brier_score"] = brier_score(labels, scores)
        result["ece_10bin"] = expected_calibration_error(labels, scores, n_bins=10)
    return result


def external_real_metrics(rows, scores, threshold, manifest_sha256):
    by_speaker = defaultdict(list)
    for row, genuine_score in zip(rows, scores, strict=True):
        speaker = _speaker_key(row)
        if speaker:
            by_speaker[speaker].append(genuine_score < threshold)
    return {
        "records": len(rows),
        "manifest_sha256": manifest_sha256,
        "false_alarm_on_real": float(np.mean(np.asarray(scores) < threshold)),
        "speaker_count": len(by_speaker),
        "speaker_macro_false_alarm": (
            float(np.mean([np.mean(values) for values in by_speaker.values()]))
            if len(by_speaker) and sum(map(len, by_speaker.values())) == len(rows)
            else None
        ),
    }


def _score_record(channel: str, row: dict, clip_score: float) -> dict:
    return {
        "clip_id": row.get("clip_id"),
        "channel": channel,
        "label": row.get("label"),
        "score": float(clip_score),
        "speaker_id": _speaker_key(row),
        "source": row.get("source"),
        "generator": row.get("generator"),
        "family": row.get("family"),
        "duration_bin": row.get("duration_bin"),
    }


def write_scores_archive(path: Path, records: list[dict]) -> str:
    payload = "".join(
        json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n"
        for record in records
    ).encode("utf-8")
    return write_gzip_deterministic(path, payload)


def partition_keys(rows):
    keys = set()
    for row in rows:
        keys.add("path:" + str(Path(row["path"]).resolve()))
        if row.get("clip_id"):
            keys.add("clip:" + row["clip_id"])
    return {hashlib.sha256(key.encode()).hexdigest() for key in keys}


def choose_threshold(labels, scores, score_mode="softmax"):
    if score_mode not in ("softmax", "llr"):
        raise ValueError(f"Unsupported score_mode: {score_mode!r}")
    if score_mode == "softmax":
        if set(labels) != {0, 1} or not all(isfinite(x) and 0 <= x <= 1 for x in scores):
            raise ValueError("Threshold selection needs both classes and finite genuine softmax scores")
        neutral = 0.5
    else:
        if set(labels) != {0, 1} or not all(isfinite(x) for x in scores):
            raise ValueError("Threshold selection needs both classes and finite genuine LLR scores")
        neutral = 0.0
    fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    finite = np.flatnonzero(np.isfinite(thresholds))
    best = max(finite, key=lambda i: (tpr[i] - fpr[i], -abs(thresholds[i] - neutral)))
    return float(thresholds[best])


def load_lock(path, fingerprint):
    lock = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(lock, dict):
        raise ValueError("Threshold lock must be a JSON object")
    if any(lock.get(key) != value for key, value in fingerprint.items()):
        raise ValueError("Threshold lock does not match the model, config or arm")
    threshold = lock.get("threshold")
    is_llr = fingerprint.get("version") == LOCK_VERSION_LLR
    if type(threshold) not in (int, float) or not isfinite(threshold):
        raise ValueError("Invalid genuine-score threshold lock")
    if not is_llr and not 0 <= threshold <= 1:
        raise ValueError("Invalid genuine-score threshold lock")
    required = ("dev_membership_hashes", "threshold_selected_on", "dev_records")
    missing = [key for key in required if key not in lock]
    if missing:
        raise ValueError(f"Threshold lock missing required keys: {', '.join(missing)}")
    hashes = lock["dev_membership_hashes"]
    if not isinstance(hashes, list) or not hashes or not all(isinstance(h, str) and h for h in hashes):
        raise ValueError("Threshold lock requires non-empty dev_membership_hashes")
    if not isinstance(lock["threshold_selected_on"], str) or not lock["threshold_selected_on"].strip():
        raise ValueError("Threshold lock requires a non-empty threshold_selected_on description")
    if type(lock["dev_records"]) is not int or lock["dev_records"] < 1:
        raise ValueError("Threshold lock requires a positive integer dev_records")
    return lock


def write_result(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "weights", "config", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true", help="Score dev only and write a threshold lock")
    mode.add_argument("--lock", type=Path, help="Read a frozen threshold and score test only")
    parser.add_argument("--arm", choices=("M0", "M1", "M2", "P0"))
    parser.add_argument("--g711", type=Path)
    parser.add_argument("--opus", type=Path)
    parser.add_argument("--channel", action="append", default=[], help="Repeatable NAME=PATH channel manifest")
    parser.add_argument("--external-real", type=Path, action="append", default=[])
    parser.add_argument("--score-mode", choices=("softmax", "llr"), default="softmax")
    parser.add_argument(
        "--multi-crop-eval",
        action="store_true",
        help="Average raw logits across up to 3 overlapping windows on clips longer than nb_samp",
    )
    parser.add_argument("--save-scores", type=Path, help="Write deterministic gzipped per-clip JSONL score archive")
    parser.add_argument("--seed", type=int, default=None, help="Training seed (defaults to sibling metrics.json)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    args = parser.parse_args()
    if args.output.exists() or args.batch_size < 1:
        parser.error("Use a new output path and a positive batch size")
    if args.save_scores and args.save_scores.exists():
        parser.error("Use a new --save-scores path")
    if args.freeze and (args.g711 or args.opus or args.channel or args.external_real):
        parser.error("Freeze mode uses clean dev only")

    channel_specs: list[tuple[str, Path, str | tuple[str, ...]]] = []
    seen_channels: set[str] = set()
    for channel, path in (("g711_mulaw", args.g711), ("opus", args.opus)):
        if path:
            channel_specs.append((channel, path, f"real_{channel}"))
            seen_channels.add(channel)
    for raw_spec in args.channel:
        try:
            channel, path = parse_channel_spec(raw_spec)
        except ValueError as error:
            parser.error(str(error))
        if channel in seen_channels:
            parser.error(f"Duplicate channel specification: {channel}")
        seen_channels.add(channel)
        channel_specs.append((channel, path, (channel, f"real_{channel}")))

    if args.arm:
        protocol = experiment_settings()
        if config_fingerprint(args.config) != protocol["base_config_fingerprint"]:
            parser.error("The named arm requires the original AASIST-L config")
        if args.arm == "M0":
            verify_initial_weights(args.weights, protocol)
        if args.arm in ("M1", "M2"):
            metrics_path = args.weights.parent / "metrics.json"
            if not metrics_path.is_file():
                parser.error(f"Named arm {args.arm} requires metrics.json beside --weights: {metrics_path}")
            run = json.loads(metrics_path.read_text(encoding="utf-8"))
            arm = protocol["arms"][args.arm]
            expected_steps = arm["optimizer_steps"]
            ckpt_steps = run.get("checkpoint_optimizer_steps")
            if run.get("checkpoint_selection") == "best_dev_eer":
                steps_ok = (
                    type(run.get("optimizer_steps")) is int
                    and run.get("optimizer_steps") == expected_steps
                    and type(ckpt_steps) is int
                    and 1 <= ckpt_steps <= expected_steps
                )
            else:
                steps_ok = type(ckpt_steps) is int and ckpt_steps == expected_steps
            if (run.get("arm") != args.arm or run.get("experiment") != protocol["version"]
                    or run.get("checkpoint_sha256") != sha256(args.weights)
                    or not steps_ok
                    or run.get("initial_checkpoint_sha256") != protocol["initial_checkpoint_sha256"]
                    or (args.freeze and run.get("manifest_sha256") != sha256(args.manifest))):
                parser.error("Checkpoint and recorded training protocol do not match the named arm")
        if args.arm == "P0" and sha256(args.weights) != protocol["historical"]["P0"]["checkpoint_sha256"]:
            parser.error("P0 requires the historical one-epoch checkpoint")

    fingerprint = {
        "version": lock_version_for_mode(args.score_mode),
        "checkpoint_sha256": sha256(args.weights),
        "config_sha256": sha256(args.config),
        "arm": args.arm,
    }
    split = "dev" if args.freeze else "test"
    lock = None if args.freeze else load_lock(args.lock, fingerprint)
    records = load_manifest(args.manifest, (split,))[split]
    if args.freeze and args.arm in ("M0", "M1", "M2"):
        require_clean_development(records)
    if {row["label"] for row in records} != {0, 1}:
        parser.error(f"{split} requires both classes")
    keys = partition_keys(records)
    if lock and keys.intersection(lock["dev_membership_hashes"]):
        parser.error("Test overlaps threshold-selection dev by path or clip_id")
    conditions = {"clean": records}
    for channel, path, expected_channel in channel_specs:
        variants = paired_rows(path, records, expected_channel)
        if lock and partition_keys(variants).intersection(lock["dev_membership_hashes"]):
            parser.error("Channel test overlaps threshold-selection dev by path or clip_id")
        conditions[channel] = variants

    device = torch.device(args.device)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    model = build_model(config, device)
    model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    model.eval()
    samples = config["model_config"]["nb_samp"]
    resolved_seed = _resolve_seed(args.weights, args.seed)
    git_info = git_commit_info()

    if args.freeze:
        scores = _score_rows(model, records, samples, args.batch_size, device, args.score_mode, args.multi_crop_eval)
        threshold_desc = (
            "clean dev, maximum balanced accuracy, genuine score"
            if args.score_mode == "softmax"
            else "clean dev, maximum balanced accuracy, genuine llr score"
        )
        lock_payload = {
            **fingerprint,
            "score_mode": args.score_mode,
            "multi_crop_eval": bool(args.multi_crop_eval),
            "seed": resolved_seed,
            "git": git_info,
            "threshold": choose_threshold([row["label"] for row in records], scores, args.score_mode),
            "threshold_selected_on": threshold_desc,
            "dev_manifest_sha256": sha256(args.manifest),
            "dev_membership_hashes": sorted(keys),
            "dev_records": len(records),
            "device": str(device),
        }
        if args.save_scores:
            archived = [_score_record("clean", row, clip_score) for row, clip_score in zip(records, scores, strict=True)]
            lock_payload["scores_path"] = portable_path(args.save_scores)
            lock_payload["scores_sha256"] = write_scores_archive(args.save_scores, archived)
        write_result(args.output, lock_payload)
        return 0

    threshold = lock["threshold"]
    output = {
        **fingerprint,
        "score_mode": args.score_mode,
        "multi_crop_eval": bool(args.multi_crop_eval),
        "seed": resolved_seed,
        "git": git_info,
        "manifest_sha256": sha256(args.manifest),
        "channel_manifest_sha256": {
            name: sha256(path) for name, path, _ in channel_specs
        },
        "threshold_lock_sha256": sha256(args.lock),
        "threshold_selected_on": lock["threshold_selected_on"],
        "threshold": threshold,
        "dev_records": lock["dev_records"],
        "device": str(device),
        "test": {},
    }
    archived_scores: list[dict] = []
    for name, rows in conditions.items():
        print(f"Scoring {len(rows)} {name} test clips", flush=True)
        scores = _score_rows(model, rows, samples, args.batch_size, device, args.score_mode, args.multi_crop_eval)
        output["test"][name] = metrics(rows, scores, threshold, args.score_mode)
        if args.save_scores:
            archived_scores.extend(
                _score_record(name, row, clip_score)
                for row, clip_score in zip(rows, scores, strict=True)
            )
    baseline = output["test"]["clean"]
    for name, result in output["test"].items():
        if name != "clean":
            result["change_from_clean"] = {
                metric: result[metric] - baseline[metric]
                for metric in ("eer", "false_alarm_on_real", "missed_synthetic", "balanced_accuracy")
            }
    output["external_real"] = {}
    for path in args.external_real:
        external = []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("split") != "test" or row.get("label") != 1:
                    raise ValueError(f"External genuine manifest contains non-test or synthetic data: {path}")
                row["path"] = str(audio_path(row["path"], path))
                external.append(row)
        if not external or path.name in output["external_real"]:
            raise ValueError(f"External genuine manifest is empty or repeated: {path}")
        if partition_keys(external).intersection(lock["dev_membership_hashes"]):
            raise ValueError(f"External control overlaps threshold-selection dev: {path}")
        scores = _score_rows(model, external, samples, args.batch_size, device, args.score_mode, args.multi_crop_eval)
        output["external_real"][path.name] = external_real_metrics(external, scores, threshold, sha256(path))
        if args.save_scores:
            archived_scores.extend(
                _score_record(f"external_real:{path.name}", row, clip_score)
                for row, clip_score in zip(external, scores, strict=True)
            )
    if args.save_scores:
        output["scores_path"] = portable_path(args.save_scores)
        output["scores_sha256"] = write_scores_archive(args.save_scores, archived_scores)
    write_result(args.output, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
