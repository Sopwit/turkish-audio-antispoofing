#!/usr/bin/env python3
"""Reproducible metadata shortcut audit for single-manifest protocols (v2/v3/v4/v5)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from audit_metadata_shortcut import describe, evaluate, samples
from project_paths import audio_path
from reproducibility import portable_path, sha256_file

SILENCE_DBFS_THRESHOLD = -40.0
DBFS_FLOOR = 1e-6  # -120.0 dBFS floor

ACOUSTIC_SUITES: dict[str, tuple[str, ...]] = {
    "silence_only": (
        "lead_sil_s",
        "trail_sil_s",
        "sil_ratio",
        "active_duration_s",
    ),
    "loudness_snr_only": (
        "rms_dbfs",
        "peak_dbfs",
        "crest_db",
        "noise_floor_p10_dbfs",
        "pseudo_snr_db",
        "exact_zero_sample_ratio",
    ),
    "spectral_bw_only": (
        "zcr_mean",
        "spectral_centroid_hz",
        "spectral_rolloff85_hz",
        "eff_bw99_hz",
        "hf_ratio_7k",
    ),
}
ALL_ACOUSTIC_FEATURES: tuple[str, ...] = tuple(
    feature for fields in ACOUSTIC_SUITES.values() for feature in fields
)
ACOUSTIC_SUITES["all_acoustic_probes"] = ALL_ACOUSTIC_FEATURES

ACOUSTIC_WARNING_THRESHOLDS: dict[str, float] = {
    "silence_only": 0.60,
    "loudness_snr_only": 0.60,
    "spectral_bw_only": 0.65,
    "all_acoustic_probes": 0.65,
}


def extract_acoustic_features(wav_path: Path) -> dict[str, float]:
    """Compute fast waveform-level acoustic shortcut features for a single clip."""
    import numpy as np
    import soundfile as sf
    from scipy import signal

    data, sr = sf.read(str(wav_path), dtype="float64", always_2d=True)
    y = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
    n_samples = int(y.shape[0])
    if n_samples == 0 or sr <= 0:
        floor_db = float(20.0 * np.log10(DBFS_FLOOR))
        return {
            "lead_sil_s": 0.0,
            "trail_sil_s": 0.0,
            "sil_ratio": 1.0,
            "active_duration_s": 0.0,
            "rms_dbfs": floor_db,
            "peak_dbfs": floor_db,
            "crest_db": 0.0,
            "noise_floor_p10_dbfs": floor_db,
            "pseudo_snr_db": 0.0,
            "exact_zero_sample_ratio": 1.0,
            "zcr_mean": 0.0,
            "spectral_centroid_hz": 0.0,
            "spectral_rolloff85_hz": 0.0,
            "eff_bw99_hz": 0.0,
            "hf_ratio_7k": 0.0,
        }

    duration_s = n_samples / float(sr)
    frame_len = max(1, int(round(0.025 * sr)))
    hop_len = max(1, int(round(0.010 * sr)))

    if n_samples >= frame_len:
        frames = np.lib.stride_tricks.sliding_window_view(y, frame_len)[::hop_len]
    else:
        frames = y[np.newaxis, :]
    n_frames = int(frames.shape[0])

    # Silence suite (25 ms frames, 10 ms hop, < -40 dBFS threshold)
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
    frame_dbfs = 20.0 * np.log10(np.maximum(frame_rms, DBFS_FLOOR))
    silent_mask = frame_dbfs < SILENCE_DBFS_THRESHOLD
    sil_ratio = float(np.mean(silent_mask))
    active_idx = np.flatnonzero(~silent_mask)
    if active_idx.size == 0:
        lead_sil_s = duration_s
        trail_sil_s = duration_s
        active_duration_s = 0.0
    else:
        first_active = int(active_idx[0])
        last_active = int(active_idx[-1])
        lead_sil_s = (first_active * hop_len) / float(sr)
        trail_sil_s = ((n_frames - 1 - last_active) * hop_len) / float(sr)
        active_duration_s = duration_s * (1.0 - sil_ratio)

    # Loudness / SNR suite
    rms = float(np.sqrt(np.mean(y * y)))
    peak = float(np.max(np.abs(y)))
    rms_dbfs = float(20.0 * np.log10(max(rms, DBFS_FLOOR)))
    peak_dbfs = float(20.0 * np.log10(max(peak, DBFS_FLOOR)))
    crest_db = float(peak_dbfs - rms_dbfs)
    noise_floor_p10_dbfs = float(np.percentile(frame_dbfs, 10))
    pseudo_snr_db = float(np.percentile(frame_dbfs, 90) - noise_floor_p10_dbfs)
    exact_zero_sample_ratio = float(np.mean(y == 0.0))

    # Spectral / Bandwidth suite
    if frames.shape[1] > 1:
        frame_signs = frames >= 0.0
        frame_zcr = np.mean(frame_signs[:, :-1] != frame_signs[:, 1:], axis=1)
        zcr_frames = frame_zcr[active_idx] if active_idx.size > 0 else frame_zcr
        zcr_mean = float(np.mean(zcr_frames))
    else:
        zcr_mean = 0.0

    nperseg = min(512, n_samples)
    noverlap = nperseg // 2 if n_samples > nperseg else 0
    freqs, _, zxx = signal.stft(
        y,
        fs=sr,
        nperseg=nperseg,
        noverlap=noverlap,
        boundary=None,
        padded=False,
    )
    mag = np.abs(zxx)
    power = mag * mag
    power_total = np.sum(power, axis=1)
    total_energy = float(np.sum(power_total))
    if mag.size == 0 or total_energy <= 1e-18:
        spectral_centroid_hz = 0.0
        spectral_rolloff85_hz = 0.0
        eff_bw99_hz = 0.0
        hf_ratio_7k = 0.0
    else:
        frame_energy = np.sum(power, axis=0)
        max_frame_energy = float(np.max(frame_energy))
        active_stft = frame_energy > (1e-4 * max_frame_energy)
        act_mag = mag[:, active_stft] if np.any(active_stft) else mag
        act_mag_sum = np.maximum(np.sum(act_mag, axis=0), 1e-18)
        frame_centroids = np.sum(freqs[:, np.newaxis] * act_mag, axis=0) / act_mag_sum
        spectral_centroid_hz = float(np.mean(frame_centroids))

        cum_mag = np.cumsum(act_mag, axis=0)
        rolloff_idx = np.argmax(cum_mag >= (0.85 * act_mag_sum[np.newaxis, :]), axis=0)
        spectral_rolloff85_hz = float(np.mean(freqs[rolloff_idx]))

        cum_power = np.cumsum(power_total)
        bw99_idx = int(np.argmax(cum_power >= (0.99 * total_energy)))
        eff_bw99_hz = float(freqs[bw99_idx])

        hf_mask = freqs >= 7000.0
        hf_ratio_7k = (
            float(np.sum(power_total[hf_mask]) / total_energy)
            if np.any(hf_mask)
            else 0.0
        )

    return {
        "lead_sil_s": float(lead_sil_s),
        "trail_sil_s": float(trail_sil_s),
        "sil_ratio": float(sil_ratio),
        "active_duration_s": float(active_duration_s),
        "rms_dbfs": float(rms_dbfs),
        "peak_dbfs": float(peak_dbfs),
        "crest_db": float(crest_db),
        "noise_floor_p10_dbfs": float(noise_floor_p10_dbfs),
        "pseudo_snr_db": float(pseudo_snr_db),
        "exact_zero_sample_ratio": float(exact_zero_sample_ratio),
        "zcr_mean": float(zcr_mean),
        "spectral_centroid_hz": float(spectral_centroid_hz),
        "spectral_rolloff85_hz": float(spectral_rolloff85_hz),
        "eff_bw99_hz": float(eff_bw99_hz),
        "hf_ratio_7k": float(hf_ratio_7k),
    }


def _build_feature_matrix(
    feature_rows: list[dict[str, float]],
    fields: tuple[str, ...],
):
    import numpy as np

    return np.asarray(
        [[row[field] for field in fields] for row in feature_rows],
        dtype=np.float64,
    )


def _score_feature_subset(
    train_x,
    train_y: list[int],
    eval_sets: dict[str, tuple[object, list[int]]],
) -> dict[str, dict[str, float]]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    models = {
        "decision_tree": DecisionTreeClassifier(max_depth=3, random_state=2209),
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=500, random_state=2209),
        ),
    }
    fitted = {name: model.fit(train_x, train_y) for name, model in models.items()}

    scores_by_split: dict[str, dict[str, float]] = {}
    for split_name, (eval_x, eval_y) in eval_sets.items():
        split_scores = {
            model_name: float(balanced_accuracy_score(eval_y, model.predict(eval_x)))
            for model_name, model in fitted.items()
        }
        split_scores["max"] = max(split_scores.values())
        scores_by_split[split_name] = split_scores
    return scores_by_split


def evaluate_acoustic_probes(
    manifest_path: Path,
    train_rows: list[dict],
    tests: dict[str, tuple[list[dict], list[dict]]],
    *,
    top_k: int = 5,
) -> tuple[dict[str, dict[str, dict[str, float]]], bool, list[dict[str, object]]]:
    """Evaluate waveform-level acoustic shortcut suites and single-feature leaks."""
    train_y = [row["label"] for row in train_rows]
    if set(train_y) != {0, 1}:
        raise ValueError("train requires both classes")

    train_features = [
        extract_acoustic_features(audio_path(row["path"], manifest_path))
        for row in train_rows
    ]
    eval_features: dict[str, tuple[list[dict[str, float]], list[int]]] = {}
    for split_name, (rows, _) in tests.items():
        labels = [row["label"] for row in rows]
        if set(labels) != {0, 1}:
            raise ValueError(f"{split_name} requires both classes")
        feats = [
            extract_acoustic_features(audio_path(row["path"], manifest_path))
            for row in rows
        ]
        eval_features[split_name] = (feats, labels)

    acoustic_probes: dict[str, dict[str, dict[str, float]]] = {
        split_name: {} for split_name in tests
    }
    for suite_name, fields in ACOUSTIC_SUITES.items():
        train_x = _build_feature_matrix(train_features, fields)
        eval_sets = {
            split_name: (_build_feature_matrix(feats, fields), labels)
            for split_name, (feats, labels) in eval_features.items()
        }
        scores_by_split = _score_feature_subset(train_x, train_y, eval_sets)
        for split_name, split_scores in scores_by_split.items():
            acoustic_probes[split_name][suite_name] = split_scores

    acoustic_shortcut_warning = any(
        split_scores[suite_name]["max"] > threshold
        for split_scores in acoustic_probes.values()
        for suite_name, threshold in ACOUSTIC_WARNING_THRESHOLDS.items()
    )

    feature_to_suite = {
        field: suite_name
        for suite_name, fields in ACOUSTIC_SUITES.items()
        if suite_name != "all_acoustic_probes"
        for field in fields
    }
    single_feature_leaks: list[dict[str, object]] = []
    for field in ALL_ACOUSTIC_FEATURES:
        fields = (field,)
        train_x = _build_feature_matrix(train_features, fields)
        eval_sets = {
            split_name: (_build_feature_matrix(feats, fields), labels)
            for split_name, (feats, labels) in eval_features.items()
        }
        scores_by_split = _score_feature_subset(train_x, train_y, eval_sets)
        max_bacc = max(split_scores["max"] for split_scores in scores_by_split.values())
        single_feature_leaks.append({
            "feature": field,
            "suite": feature_to_suite[field],
            "max_balanced_accuracy": float(max_bacc),
            "by_split": scores_by_split,
        })

    single_feature_leaks.sort(
        key=lambda item: (-float(item["max_balanced_accuracy"]), str(item["feature"]))
    )
    return acoustic_probes, acoustic_shortcut_warning, single_feature_leaks[:top_k]


def audit_manifest(
    manifest_path: Path,
    *,
    train_split: str = "train",
    dev_split: str = "dev",
    test_split: str = "test",
    protocol: str = "metadata-shortcut-v3-clean-check",
    acoustic: bool = False,
) -> dict[str, object]:
    """Evaluate metadata shortcut baselines (and optional acoustic probes) from ``train_split`` to dev/test."""
    train = samples(manifest_path, {train_split})
    if not train[0]:
        raise ValueError(f"No rows found for train split {train_split!r}")

    tests: dict[str, tuple[list[dict], list[dict]]] = {}
    for label, split_name in (("dev_clean", dev_split), ("test_clean", test_split)):
        cohort = samples(manifest_path, {split_name})
        if cohort[0]:
            tests[label] = cohort
    if not tests:
        raise ValueError("No evaluation rows found for dev or test splits")

    balanced_accuracy = evaluate(train, tests)
    max_source_only = max(item["source_only"] for item in balanced_accuracy.values())
    max_format_only = max(item["format_only"] for item in balanced_accuracy.values())
    shortcut_warning = max_source_only > 0.65 or max_format_only > 0.60
    sci_01_status = "OPEN" if shortcut_warning else "METADATA_SHORTCUTS_OK"

    if shortcut_warning:
        reasons = []
        if max_source_only > 0.65:
            reasons.append(f"source_only={max_source_only:g} > 0.65")
        if max_format_only > 0.60:
            reasons.append(f"format_only={max_format_only:g} > 0.60")
        warning_note = (
            f"KISAYOL UYARISI: {', '.join(reasons)}. "
            "Mevcut yerel veri setleri paired (ayni kaynak/cumle/oturum) olmadigi icin "
            "metadata alani gercek/sentetik sinifini ayirmaya devam etmektedir. SCI-01 acik kalir."
        )
    else:
        warning_note = (
            f"Metadata kisayol esikleri asilmadi (max source_only={max_source_only:g}, "
            f"max format_only={max_format_only:g})."
        )

    conditions = {"train": train, **tests}
    result: dict[str, object] = {
        "protocol": protocol,
        "scope": "train->dev and train->test (clean 16 kHz mono PCM_16 RMS-normalized)",
        "manifest": portable_path(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "train_count": len(train[0]),
        "eval_counts": {name: len(rows) for name, (rows, _) in tests.items()},
        "balanced_accuracy": balanced_accuracy,
        "shortcut_warning": shortcut_warning,
        "sci_01_status": sci_01_status,
        "warning_note": warning_note,
        "metadata_by_condition": {
            name: describe(rows, features) for name, (rows, features) in conditions.items()
        },
    }
    if acoustic:
        acoustic_probes, acoustic_shortcut_warning, top_acoustic_leaks = (
            evaluate_acoustic_probes(manifest_path, train[0], tests)
        )
        result["acoustic_probes"] = acoustic_probes
        result["acoustic_shortcut_warning"] = acoustic_shortcut_warning
        result["top_acoustic_leaks"] = top_acoustic_leaks
        if acoustic_shortcut_warning:
            if not shortcut_warning:
                result["warning_note"] = (
                    f"{warning_note} "
                    "AKUSTIK KISAYOL UYARISI: Dalga formu duzeyinde akustik kisayol esigi asildi; "
                    "SCI-01 acik kalir."
                )
            result["shortcut_warning"] = True
            result["sci_01_status"] = "OPEN"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--dev-split", default="dev")
    parser.add_argument("--test-split", default="test")
    parser.add_argument("--protocol", default="metadata-shortcut-v3-clean-check")
    parser.add_argument(
        "--acoustic",
        action="store_true",
        help="Run waveform-level acoustic shortcut probes (silence, loudness/SNR, spectral/bandwidth).",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file")
    result = audit_manifest(
        args.manifest,
        train_split=args.train_split,
        dev_split=args.dev_split,
        test_split=args.test_split,
        protocol=args.protocol,
        acoustic=args.acoustic,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
