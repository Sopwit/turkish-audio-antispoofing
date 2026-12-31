"""Core signal-processing, speaker-repartitioning, sampling, and audit utilities for Protocol v6.

All heavy scientific dependencies (`numpy`, `scipy`, `soundfile`, `pyarrow`) are imported
lazily inside functions so bare Python environments can import and use pure-Python
helpers safely.
"""

from __future__ import annotations

import hashlib
import io
import math
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

TARGET_SR = 16000
TARGET_RMS_DBFS = -20.0
PEAK_CAP_DBFS = -1.0
MIN_DUR = 2.5
MAX_DUR = 8.0
BIN_WIDTH = 0.5
SYN_TTS = "Synthetic_Turkish_TTS_Data"
ROLES = ("source", "target", "reference")


def _extract_speaker_id(row: Mapping[str, Any]) -> str:
    """Return the canonical speaker identifier for a candidate or manifest row."""
    roles = row.get("speaker_roles")
    if isinstance(roles, Mapping):
        source_role = roles.get("source")
        if isinstance(source_role, Mapping):
            role_id = source_role.get("id")
            if isinstance(role_id, str) and role_id.strip():
                return role_id.strip()
    for key in ("speaker_id", "client_id"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    groups = row.get("groups")
    if isinstance(groups, Mapping):
        client_group = groups.get("client_id_group")
        if isinstance(client_group, str) and client_group.strip():
            return client_group.strip()
    return ""


def trim_silence(
    audio: Any,
    sr: int,
    *,
    top_db: float = 30.0,
    margin_s_range: tuple[float, float] = (0.02, 0.15),
    rng_seed: int = 0,
) -> Any:
    """Trim leading/trailing silence with adaptive energy VAD and add symmetric margin.

    Both classes receive margins sampled from the identical distribution so leading and
    trailing silence duration cannot act as a class shortcut.
    """
    import numpy as np

    data = np.asarray(audio, dtype=np.float32)
    if data.size == 0:
        raise ValueError("Cannot trim empty audio array")
    if sr <= 0:
        raise ValueError("Sample rate must be positive")
    if top_db <= 0:
        raise ValueError("top_db must be positive")
    low_m, high_m = margin_s_range
    if low_m < 0.0 or high_m < low_m:
        raise ValueError("margin_s_range must satisfy 0 <= min <= max")

    if data.ndim > 1:
        data = data.mean(axis=1).astype(np.float32)

    frame_len = max(1, int(round(0.025 * sr)))
    hop_len = max(1, int(round(0.010 * sr)))

    n_samples = int(data.shape[0])
    if n_samples >= frame_len:
        frames = np.lib.stride_tricks.sliding_window_view(data, frame_len)[::hop_len]
    else:
        frames = data[np.newaxis, :]

    frame_rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    peak_rms = float(np.max(frame_rms))
    if peak_rms <= 1e-12:
        return data.copy()

    threshold = peak_rms * (10.0 ** (-top_db / 20.0))
    active = np.flatnonzero(frame_rms >= threshold)
    if active.size == 0:
        return data.copy()

    first_frame = int(active[0])
    last_frame = int(active[-1])
    start = first_frame * hop_len
    end = min(n_samples, last_frame * hop_len + frame_len)

    rng = random.Random(rng_seed)
    margin_s = low_m if low_m == high_m else rng.uniform(low_m, high_m)
    margin_samples = int(round(margin_s * sr))

    slice_start = max(0, start - margin_samples)
    slice_end = min(n_samples, end + margin_samples)
    trimmed = data[slice_start:slice_end]

    left_pad = max(0, margin_samples - (start - slice_start))
    right_pad = max(0, margin_samples - (slice_end - end))
    if left_pad > 0 or right_pad > 0:
        trimmed = np.concatenate([
            np.zeros(left_pad, dtype=np.float32),
            trimmed,
            np.zeros(right_pad, dtype=np.float32),
        ])
    return trimmed.astype(np.float32, copy=False)


def add_comfort_noise(
    audio: Any,
    *,
    noise_dbfs_range: tuple[float, float] = (-55.0, -45.0),
    rng_seed: int = 0,
) -> Any:
    """Eliminate dead digital zeros by adding low-level shaped comfort noise."""
    import numpy as np
    from scipy.signal import lfilter

    data = np.asarray(audio, dtype=np.float32)
    if data.size == 0:
        raise ValueError("Cannot add comfort noise to empty audio array")
    low_db, high_db = noise_dbfs_range
    if high_db < low_db:
        raise ValueError("noise_dbfs_range must satisfy min <= max")

    if data.ndim > 1:
        data = data.mean(axis=1).astype(np.float32)

    rng = np.random.default_rng(rng_seed)
    noise_dbfs = low_db if low_db == high_db else float(rng.uniform(low_db, high_db))
    target_rms = 10.0 ** (noise_dbfs / 20.0)

    white = rng.standard_normal(data.shape[0]).astype(np.float64)
    # Gentle 1-pole low-pass shaping mimics natural room-tone noise floor.
    shaped = lfilter([1.0], [1.0, -0.5], white)
    rms = float(np.sqrt(np.mean(shaped * shaped)) + 1e-12)
    noise = (shaped * (target_rms / rms)).astype(np.float32)

    out = np.clip(data + noise, -1.0, 1.0).astype(np.float32)
    return out


def lowpass_7k(
    audio: Any,
    sr: int,
    *,
    cutoff_hz: float = 7200.0,
    order: int = 6,
) -> Any:
    """Apply a zero-phase (`sosfiltfilt`) Butterworth low-pass filter to equalize HF cutoffs."""
    import numpy as np
    from scipy.signal import butter, sosfiltfilt

    data = np.asarray(audio, dtype=np.float32)
    if data.size == 0:
        raise ValueError("Cannot filter empty audio array")
    if sr <= 0:
        raise ValueError("Sample rate must be positive")
    if cutoff_hz <= 0:
        raise ValueError("cutoff_hz must be positive")
    if order < 1:
        raise ValueError("order must be >= 1")

    if data.ndim > 1:
        data = data.mean(axis=1).astype(np.float32)

    nyquist = 0.5 * float(sr)
    if cutoff_hz >= nyquist or data.shape[0] <= 3:
        return data.astype(np.float32, copy=True)

    sos = butter(order, cutoff_hz / nyquist, btype="low", output="sos")
    default_padlen = 3 * (2 * sos.shape[0] + 1)
    if data.shape[0] <= default_padlen:
        filtered = sosfiltfilt(sos, data.astype(np.float64), padlen=max(0, data.shape[0] - 1))
    else:
        filtered = sosfiltfilt(sos, data.astype(np.float64))
    return np.clip(filtered, -1.0, 1.0).astype(np.float32)


def normalize_audio(
    audio: Any,
    sr: int,
    *,
    target_sr: int = TARGET_SR,
    target_rms_dbfs: float = TARGET_RMS_DBFS,
    peak_cap_dbfs: float = PEAK_CAP_DBFS,
) -> tuple[Any, float]:
    """Convert to mono float32, resample cleanly, RMS-normalize, and apply a peak cap."""
    import numpy as np
    from scipy.signal import resample_poly

    data = np.asarray(audio, dtype=np.float32)
    if data.size == 0:
        raise ValueError("Cannot normalize empty audio array")
    if sr <= 0 or target_sr <= 0:
        raise ValueError("Sample rates must be positive")

    if data.ndim > 1:
        data = data.mean(axis=1).astype(np.float32)

    if int(sr) != int(target_sr):
        g = math.gcd(int(sr), int(target_sr))
        data = resample_poly(data, int(target_sr) // g, int(sr) // g).astype(np.float32)

    rms = float(np.sqrt(np.mean(np.square(data, dtype=np.float64))) + 1e-12)
    target_rms = 10.0 ** (target_rms_dbfs / 20.0)
    data = data * (target_rms / rms)

    peak_cap_linear = 10.0 ** (peak_cap_dbfs / 20.0)
    peak = float(np.max(np.abs(data)) + 1e-12)
    if peak > peak_cap_linear:
        data = data * (peak_cap_linear / peak)

    data = np.clip(data, -1.0, 1.0).astype(np.float32)
    actual_rms = float(np.sqrt(np.mean(np.square(data, dtype=np.float64))) + 1e-12)
    actual_dbfs = round(20.0 * math.log10(actual_rms), 2)
    return data, actual_dbfs


def duration_bin(
    duration_s: float,
    *,
    min_dur: float = MIN_DUR,
    max_dur: float = MAX_DUR,
    bin_width: float = BIN_WIDTH,
) -> str | None:
    """Map a clip duration in seconds to its fixed-width bin label, or None if out of range."""
    if bin_width <= 0 or max_dur <= min_dur:
        raise ValueError("Invalid duration grid parameters")
    if duration_s < min_dur or duration_s > max_dur:
        return None
    num_bins = max(1, int(round((max_dur - min_dur) / bin_width)))
    idx = min(int((duration_s - min_dur) / bin_width), num_bins - 1)
    lo = min_dur + idx * bin_width
    return f"{lo:.1f}-{lo + bin_width:.1f}"


def repartition_cv_speakers(
    rows: Iterable[Mapping[str, Any]],
    *,
    seed: int = 2209,
    train_ratio: float = 0.60,
    dev_ratio: float = 0.15,
) -> list[dict[str, Any]]:
    """Deterministically re-partition verified speaker groups across train/dev/test.

    Speakers are stratified into log2 clip-count strata so heavy, medium, and light
    speakers are distributed proportionally across splits with zero cross-split speaker
    overlap.
    """
    if train_ratio <= 0.0 or dev_ratio <= 0.0 or train_ratio + dev_ratio >= 1.0:
        raise ValueError("train_ratio and dev_ratio must be positive and sum to < 1.0")

    test_ratio = 1.0 - train_ratio - dev_ratio
    ratios = {"train": train_ratio, "dev": dev_ratio, "test": test_ratio}
    splits = ("train", "dev", "test")

    by_speaker: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        sid = _extract_speaker_id(row)
        if sid:
            by_speaker[sid].append(row)

    if not by_speaker:
        return []

    # Group speakers into log2 clip-count strata (largest clip counts first).
    strata: dict[int, list[str]] = defaultdict(list)
    for sid, items in by_speaker.items():
        stratum = int(math.floor(math.log2(max(1, len(items)))))
        strata[stratum].append(sid)

    rng = random.Random(seed)
    ordered_speakers: list[str] = []
    for stratum in sorted(strata.keys(), reverse=True):
        sids = sorted(strata[stratum])
        rng.shuffle(sids)
        ordered_speakers.extend(sids)

    assigned_speakers: Counter[str] = Counter()
    assigned_clips: Counter[str] = Counter()
    total_assigned_speakers = 0
    total_assigned_clips = 0
    speaker_to_split: dict[str, str] = {}
    total_speakers = len(ordered_speakers)

    for idx, sid in enumerate(ordered_speakers):
        cnt = len(by_speaker[sid])
        remaining = total_speakers - idx
        empty_splits = [sp for sp in splits if assigned_speakers[sp] == 0]
        if total_speakers >= len(splits) and empty_splits and remaining <= len(empty_splits):
            chosen_split = max(empty_splits, key=lambda sp: ratios[sp])
        else:
            chosen_split = max(
                splits,
                key=lambda sp: (
                    ratios[sp] * (total_assigned_speakers + 1) - assigned_speakers[sp],
                    ratios[sp] * (total_assigned_clips + cnt) - assigned_clips[sp],
                ),
            )
        speaker_to_split[sid] = chosen_split
        assigned_speakers[chosen_split] += 1
        assigned_clips[chosen_split] += cnt
        total_assigned_speakers += 1
        total_assigned_clips += cnt

    repartitioned: list[dict[str, Any]] = []
    for sid in sorted(by_speaker.keys()):
        assigned = speaker_to_split[sid]
        for row in by_speaker[sid]:
            repartitioned.append({**row, "split": assigned})
    return repartitioned


def _normalize_pool_by_bin(
    pool: Sequence[Mapping[str, Any]] | Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    by_bin: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if isinstance(pool, Mapping):
        for bin_label, items in pool.items():
            for item in items:
                entry = dict(item)
                entry.setdefault("duration_bin", bin_label)
                by_bin[str(bin_label)].append(entry)
    else:
        for item in pool:
            bin_label = item.get("duration_bin")
            if bin_label is None and "duration_s" in item:
                bin_label = duration_bin(float(item["duration_s"]))
            if bin_label is not None:
                entry = dict(item)
                entry["duration_bin"] = str(bin_label)
                by_bin[str(bin_label)].append(entry)
    return by_bin


def select_speaker_capped_balanced(
    cv_pool: Sequence[Mapping[str, Any]] | Mapping[str, Sequence[Mapping[str, Any]]],
    synth_pool: Sequence[Mapping[str, Any]] | Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    per_speaker_cap: int,
    seed: int = 2209,
    target_per_bin: int | None = None,
) -> list[dict[str, Any]]:
    """Least-used-speaker-first round-robin sampling per duration bin with 1:1 class match.

    Enforces a global `per_speaker_cap` on real speakers across all duration bins while
    matching real and synthetic counts 1:1 within every duration bin.
    """
    if per_speaker_cap < 1:
        raise ValueError("per_speaker_cap must be >= 1")
    if target_per_bin is not None and target_per_bin < 1:
        raise ValueError("target_per_bin must be >= 1 when provided")

    cv_by_bin = _normalize_pool_by_bin(cv_pool)
    syn_by_bin = _normalize_pool_by_bin(synth_pool)

    common_bins = sorted(
        set(cv_by_bin.keys()) & set(syn_by_bin.keys()),
        key=lambda b: (min(len(cv_by_bin[b]), len(syn_by_bin[b])), b),
    )

    rng = random.Random(seed)
    speaker_used: Counter[str] = Counter()
    selected_real: list[dict[str, Any]] = []
    selected_syn: list[dict[str, Any]] = []

    for b in common_bins:
        # Group real candidates by speaker id and shuffle clips per speaker deterministically.
        by_speaker: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in cv_by_bin[b]:
            sid = _extract_speaker_id(item) or f"__unknown_{len(by_speaker)}"
            by_speaker[sid].append(item)

        speaker_keys = sorted(by_speaker.keys())
        for sid in speaker_keys:
            rng.shuffle(by_speaker[sid])

        # Group synthetic candidates by (family, source) and interleave round-robin.
        syn_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for item in syn_by_bin[b]:
            key = (str(item.get("family") or ""), str(item.get("source") or ""))
            syn_groups[key].append(item)
        group_keys = sorted(syn_groups.keys())
        for key in group_keys:
            rng.shuffle(syn_groups[key])
        syn_ordered: list[dict[str, Any]] = []
        while any(syn_groups[k] for k in group_keys):
            for key in group_keys:
                if syn_groups[key]:
                    syn_ordered.append(syn_groups[key].pop())

        limit = len(syn_ordered)
        if target_per_bin is not None:
            limit = min(limit, target_per_bin)
        if limit <= 0:
            continue

        # Assign a deterministic tie-break order for speakers within this bin.
        tie_order = list(speaker_keys)
        rng.shuffle(tie_order)
        tie_rank = {sid: rank for rank, sid in enumerate(tie_order)}

        chosen_real: list[dict[str, Any]] = []
        while len(chosen_real) < limit:
            eligible = [
                sid for sid in speaker_keys
                if by_speaker[sid] and speaker_used[sid] < per_speaker_cap
            ]
            if not eligible:
                break
            best_sid = min(eligible, key=lambda sid: (speaker_used[sid], tie_rank[sid]))
            chosen_real.append(by_speaker[best_sid].pop())
            speaker_used[best_sid] += 1

        pair_n = min(len(chosen_real), len(syn_ordered))
        if pair_n > 0:
            selected_real.extend(chosen_real[:pair_n])
            selected_syn.extend(syn_ordered[:pair_n])

    return selected_real + selected_syn


def speaker_concentration_metrics(rows: Iterable[Mapping[str, Any]]) -> dict[str, float | int]:
    """Compute speaker diversity and concentration metrics (`exp(H)` effective count)."""
    counts: Counter[str] = Counter()
    for row in rows:
        sid = _extract_speaker_id(row)
        if sid:
            counts[sid] += 1

    total = sum(counts.values())
    if total == 0:
        return {
            "unique_speakers": 0,
            "top3_share": 0.0,
            "top10_share": 0.0,
            "effective_speaker_count": 0.0,
        }

    ordered = sorted(counts.values(), reverse=True)
    top3_share = sum(ordered[:3]) / total
    top10_share = sum(ordered[:10]) / total
    entropy = -sum((c / total) * math.log(c / total) for c in ordered)
    effective_speaker_count = math.exp(entropy)
    return {
        "unique_speakers": len(counts),
        "top3_share": float(top3_share),
        "top10_share": float(top10_share),
        "effective_speaker_count": float(effective_speaker_count),
    }


def session_audit(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Verify zero cross-split overlap on `groups.session` and `speaker_roles.source.id`."""
    session_splits: dict[str, set[str]] = defaultdict(set)
    speaker_splits: dict[str, set[str]] = defaultdict(set)

    for row in rows:
        split = row.get("split")
        if not isinstance(split, str) or not split.strip():
            continue
        split_name = split.strip()

        groups = row.get("groups")
        if isinstance(groups, Mapping):
            session = groups.get("session")
            if isinstance(session, str) and session.strip():
                session_splits[session.strip()].add(split_name)

        roles = row.get("speaker_roles")
        if isinstance(roles, Mapping):
            source_role = roles.get("source")
            if isinstance(source_role, Mapping):
                source_id = source_role.get("id")
                if isinstance(source_id, str) and source_id.strip():
                    speaker_splits[source_id.strip()].add(split_name)

    overlapping_sessions = sorted(s for s, sps in session_splits.items() if len(sps) > 1)
    overlapping_speakers = sorted(s for s, sps in speaker_splits.items() if len(sps) > 1)

    return {
        "session_overlap_count": len(overlapping_sessions),
        "overlapping_sessions": overlapping_sessions,
        "speaker_overlap_count": len(overlapping_speakers),
        "overlapping_speakers": overlapping_speakers,
        "session_disjoint": len(overlapping_sessions) == 0,
        "speaker_disjoint": len(overlapping_speakers) == 0,
        "passed": len(overlapping_sessions) == 0 and len(overlapping_speakers) == 0,
    }


def collect_synthetic_tts_parquet_stratified(
    parquet_dir: Path | str,
    *,
    per_speaker_limit: int = 200,
    min_dur: float = MIN_DUR,
    max_dur: float = MAX_DUR,
    seed: int = 2209,
) -> dict[str, list[dict[str, Any]]]:
    """Two-pass stratified sampling across all `train-*.parquet` shards by row group.

    Pass 1 reads only lightweight metadata columns (`speaker`, `source`) row-group by
    row-group across all shards to stratify across every speaker and domain.
    Pass 2 reads audio bytes only for the selected row groups, one row group at a time,
    keeping peak memory bounded.
    """
    import pyarrow.parquet as pq
    import soundfile as sf

    if per_speaker_limit < 1:
        raise ValueError("per_speaker_limit must be >= 1")

    root = Path(parquet_dir)
    shards = sorted(root.rglob("train-*.parquet"))
    by_bin: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if not shards:
        return dict(by_bin)

    # Pass 1: Build lightweight metadata index across all shards and row groups.
    index_by_spk_dom: dict[str, dict[str, list[tuple[int, int, int]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for shard_idx, shard in enumerate(shards):
        pf = pq.ParquetFile(shard)
        available = set(pf.schema_arrow.names)
        meta_cols = [c for c in ("speaker", "source") if c in available]
        if not meta_cols:
            continue
        for rg_idx in range(pf.num_row_groups):
            rg_meta = pf.read_row_group(rg_idx, columns=meta_cols)
            n_rows = rg_meta.num_rows
            speakers = (
                rg_meta["speaker"].to_pylist() if "speaker" in meta_cols else ["unknown"] * n_rows
            )
            domains = (
                rg_meta["source"].to_pylist() if "source" in meta_cols else ["unknown"] * n_rows
            )
            for row_in_rg in range(n_rows):
                spk = str(speakers[row_in_rg] or "unknown")
                dom = str(domains[row_in_rg] or "unknown")
                index_by_spk_dom[spk][dom].append((shard_idx, rg_idx, row_in_rg))

    # Stratified selection across all domains per speaker (oversample slightly for duration filtering).
    import heapq

    rng = random.Random(seed)
    oversample_cap = max(per_speaker_limit * 2, per_speaker_limit + 20)
    selected_by_rg: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)

    for spk in sorted(index_by_spk_dom.keys()):
        dom_map = index_by_spk_dom[spk]
        dom_keys = sorted(dom_map.keys())
        for dom in dom_keys:
            rng.shuffle(dom_map[dom])

        picked = 0
        while picked < oversample_cap and any(dom_map[d] for d in dom_keys):
            for dom in dom_keys:
                if picked >= oversample_cap:
                    break
                if dom_map[dom]:
                    shard_idx, rg_idx, row_in_rg = dom_map[dom].pop()
                    selected_by_rg[(shard_idx, rg_idx)].append((picked, row_in_rg))
                    picked += 1

    # Pass 2: Read only needed row groups, one at a time, retaining the lowest-priority
    # (highest round-robin rank) `per_speaker_limit` valid clips per speaker via a bounded heap.
    kept_heaps: dict[str, list[tuple[int, str, dict[str, Any]]]] = defaultdict(list)
    for shard_idx, shard in enumerate(shards):
        rg_indices = sorted(rg for s, rg in selected_by_rg.keys() if s == shard_idx)
        if not rg_indices:
            continue
        pf = pq.ParquetFile(shard)
        available = set(pf.schema_arrow.names)
        read_cols = [c for c in ("audio", "speaker", "source") if c in available]
        if "audio" not in read_cols:
            continue

        for rg_idx in rg_indices:
            targets = sorted(selected_by_rg[(shard_idx, rg_idx)], key=lambda item: item[0])
            rg_tbl = pf.read_row_group(rg_idx, columns=read_cols)
            audio_col = rg_tbl["audio"].to_pylist()
            spk_col = (
                rg_tbl["speaker"].to_pylist()
                if "speaker" in read_cols
                else ["unknown"] * len(audio_col)
            )
            dom_col = (
                rg_tbl["source"].to_pylist()
                if "source" in read_cols
                else ["unknown"] * len(audio_col)
            )

            for priority, row_in_rg in targets:
                spk = str(spk_col[row_in_rg] or "unknown")
                heap = kept_heaps[spk]
                # Max-heap stores (-priority, origin_id, record); skip immediately if worse than current worst.
                if len(heap) >= per_speaker_limit and priority >= -heap[0][0]:
                    continue
                item = audio_col[row_in_rg]
                raw_bytes = item.get("bytes") if isinstance(item, dict) else None
                if not raw_bytes:
                    continue
                try:
                    info = sf.info(io.BytesIO(raw_bytes))
                except Exception:
                    continue
                b = duration_bin(info.duration, min_dur=min_dur, max_dur=max_dur)
                if b is None:
                    continue
                dom = str(dom_col[row_in_rg] or "unknown")
                origin_id = hashlib.sha256(
                    f"{SYN_TTS}/{shard.name}/rg{rg_idx}/{row_in_rg}/{spk}/{dom}".encode()
                ).hexdigest()
                record = {
                    "kind": "parquet_bytes",
                    "raw_bytes": raw_bytes,
                    "source": SYN_TTS,
                    "generator": f"{SYN_TTS}/FreyaAI",
                    "family": "freya",
                    "label": 0,
                    "split": "train",
                    "scenario": "tts_unverified",
                    "duration_s": float(info.duration),
                    "duration_bin": b,
                    "speaker_roles": dict.fromkeys(ROLES),
                    "groups": {
                        "producer_group": f"{SYN_TTS}/FreyaAI",
                        "tts_speaker": spk,
                        "domain": dom,
                    },
                    "origin_id": origin_id,
                }
                entry = (-priority, origin_id, record)
                if len(heap) < per_speaker_limit:
                    heapq.heappush(heap, entry)
                else:
                    heapq.heapreplace(heap, entry)

    for spk in sorted(kept_heaps.keys()):
        for _, _, record in sorted(kept_heaps[spk], key=lambda e: (-e[0], e[1])):
            by_bin[record["duration_bin"]].append(record)

    return dict(by_bin)


def probe_duration(path: Path | str) -> float | None:
    """Return audio duration in seconds using soundfile metadata header, or None on error."""
    import soundfile as sf

    try:
        return float(sf.info(str(path)).duration)
    except Exception:
        return None


def write_wav_pcm16(path: Path | str, data: Any, sr: int = TARGET_SR) -> None:
    """Write a mono 16-bit PCM WAV file, creating parent directories if needed."""
    import soundfile as sf

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), data, sr, subtype="PCM_16", format="WAV")


def preprocess_waveform(
    audio: Any,
    sr: int,
    *,
    rng_seed: int = 0,
    target_sr: int = TARGET_SR,
    target_rms_dbfs: float = TARGET_RMS_DBFS,
    peak_cap_dbfs: float = PEAK_CAP_DBFS,
    top_db: float = 30.0,
    margin_s_range: tuple[float, float] = (0.02, 0.15),
    noise_dbfs_range: tuple[float, float] = (-55.0, -45.0),
    cutoff_hz: float = 7200.0,
    lpf_order: int = 6,
) -> tuple[Any, float]:
    """Apply the unified Protocol v6 preprocessing pipeline identically across classes."""
    data, _ = normalize_audio(
        audio,
        sr,
        target_sr=target_sr,
        target_rms_dbfs=target_rms_dbfs,
        peak_cap_dbfs=peak_cap_dbfs,
    )
    data = trim_silence(
        data,
        target_sr,
        top_db=top_db,
        margin_s_range=margin_s_range,
        rng_seed=rng_seed,
    )
    data, _ = normalize_audio(
        data,
        target_sr,
        target_sr=target_sr,
        target_rms_dbfs=target_rms_dbfs,
        peak_cap_dbfs=peak_cap_dbfs,
    )
    data = add_comfort_noise(
        data,
        noise_dbfs_range=noise_dbfs_range,
        rng_seed=rng_seed ^ 0x9E3779B9,
    )
    data = lowpass_7k(
        data,
        target_sr,
        cutoff_hz=cutoff_hz,
        order=lpf_order,
    )
    return normalize_audio(
        data,
        target_sr,
        target_sr=target_sr,
        target_rms_dbfs=target_rms_dbfs,
        peak_cap_dbfs=peak_cap_dbfs,
    )
