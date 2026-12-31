#!/usr/bin/env python3
"""Train an anti-spoofing model on the Turkish JSONL manifest."""

import argparse
import importlib
import inspect
import json
import math
import random
from itertools import islice
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "aasist-source"
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from aasist_protocol import config_fingerprint, channel_training_rows, experiment_settings, require_clean_development, sha256, verify_initial_weights
from metrics import classification_metrics  # noqa: E402
from project_paths import PATHS, audio_path
from reproducibility import build_run_summary, portable_path, write_run_summary  # noqa: E402


def pad_random(audio: np.ndarray, length: int) -> np.ndarray:
    if len(audio) == 0:
        raise ValueError("Encountered an empty audio file")
    if len(audio) >= length:
        start = random.randint(0, len(audio) - length)
        return audio[start:start + length]
    repeats = (length + len(audio) - 1) // len(audio)
    return np.tile(audio, repeats)[:length]


def extract_eval_crops(audio: np.ndarray, samples: int, max_crops: int = 3) -> list[np.ndarray]:
    """Return up to ``max_crops`` deterministic overlapping windows of length ``samples``."""
    if len(audio) == 0:
        raise ValueError("Encountered an empty audio file")
    if len(audio) <= samples:
        if len(audio) < samples:
            audio = np.pad(audio, (0, samples - len(audio)), mode="wrap")
        return [audio.astype("float32", copy=True)]
    if max_crops <= 1:
        return [audio[:samples].astype("float32", copy=True)]
    max_start = len(audio) - samples
    starts = sorted({int(round(i * max_start / (max_crops - 1))) for i in range(max_crops)})
    return [audio[start:start + samples].astype("float32", copy=True) for start in starts]


def collate_multicrop(batch: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, list[int], torch.Tensor]:
    """Collate variable-crop evaluation samples into a flat crop batch with per-clip counts."""
    crops = [item[0] for item in batch]
    counts = [int(crop.shape[0]) for crop in crops]
    labels = torch.stack([item[1] for item in batch], dim=0)
    return torch.cat(crops, dim=0), counts, labels


class TurkishAudioDataset(Dataset):
    def __init__(
        self,
        records: list[dict],
        samples: int,
        training: bool,
        *,
        rawboost_algo: int = 0,
        gain_jitter_db: float = 0.0,
        seed: int | None = None,
        multi_crop: bool = False,
    ):
        self.records = records
        self.samples = samples
        self.training = training
        self.rawboost_algo = rawboost_algo
        self.gain_jitter_db = gain_jitter_db
        self.multi_crop = multi_crop
        self._rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = self.records[index]
        audio, sample_rate = sf.read(record["path"], dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if len(audio) == 0:
            raise ValueError(f"Empty audio file: {record['path']}")
        if sample_rate != 16000:
            import scipy.signal
            audio = scipy.signal.resample_poly(audio, 16000, sample_rate).astype("float32")
        if self.training:
            audio = pad_random(audio, self.samples)
            if self.rawboost_algo > 0 or self.gain_jitter_db > 0.0:
                from rawboost import apply_channel_aug_chain
                audio = apply_channel_aug_chain(
                    audio,
                    sr=16000,
                    rng=self._rng,
                    rawboost_algo=self.rawboost_algo,
                    gain_db=self.gain_jitter_db,
                )
            return torch.from_numpy(audio.copy()), torch.tensor(record["label"], dtype=torch.long)
        if self.multi_crop:
            crops = extract_eval_crops(audio, self.samples, max_crops=3)
            return torch.from_numpy(np.stack(crops, axis=0)), torch.tensor(record["label"], dtype=torch.long)
        audio = audio[:self.samples]
        if len(audio) < self.samples:
            audio = np.pad(audio, (0, self.samples - len(audio)), mode="wrap")
        return torch.from_numpy(audio.copy()), torch.tensor(record["label"], dtype=torch.long)


def load_manifest(path: Path, splits=("train", "dev", "test")) -> dict[str, list[dict]]:
    result = {split: [] for split in splits}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            split = record.get("split")
            if split in result:
                record["path"] = str(audio_path(record["path"], path))
                result[split].append(record)
    if any(not rows for rows in result.values()):
        raise ValueError(f"Manifest must contain non-empty requested splits: {', '.join(splits)}")
    return result


def build_model(config: dict, device: torch.device) -> nn.Module:
    module = importlib.import_module(f"models.{config['model_config']['architecture']}")
    model = module.Model(config["model_config"]).to(device)
    return model


def _freq_aug_kwarg(model: nn.Module) -> str | None:
    try:
        params = inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return None
    for name in ("Freq_aug", "freq_aug"):
        if name in params:
            return name
    return None


def build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float = 0.0,
    lr_min_ratio: float = 0.0,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create a per-step linear-warmup + cosine-annealing LR scheduler."""
    total = max(1, int(total_steps))
    warmup_steps = min(max(0, total - 1), max(0, int(round(total * warmup_ratio))))
    floor = max(0.0, min(1.0, float(lr_min_ratio)))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        decay_steps = max(1, total - warmup_steps)
        progress = min(1.0, max(0.0, float(step - warmup_steps) / float(decay_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return floor + (1.0 - floor) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
    max_batches=None,
    *,
    scheduler=None,
    grad_clip: float = 0.0,
    freq_aug: bool = False,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    freq_aug_key = _freq_aug_kwarg(model) if (training and freq_aug) else None
    total_loss = correct = total = 0
    batches = loader if max_batches is None else islice(loader, max_batches)
    for audio, labels in batches:
        audio, labels = audio.to(device), labels.to(device)
        with torch.set_grad_enabled(training):
            if freq_aug_key is not None:
                _, logits = model(audio, **{freq_aug_key: True})
            else:
                _, logits = model(audio)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def evaluate(
    model,
    loader,
    criterion,
    device,
    *,
    score_mode: str = "softmax",
    multi_crop: bool = False,
    max_batch_size: int | None = None,
) -> tuple[float, float, dict]:
    if score_mode not in ("softmax", "llr"):
        raise ValueError(f"Unsupported score_mode: {score_mode!r}")
    model.eval()
    total_loss = correct = total = 0
    labels: list[int] = []
    scores: list[float] = []
    with torch.inference_mode():
        for batch in loader:
            if multi_crop:
                flat_audio, crop_counts, batch_labels = batch
                batch_labels = batch_labels.to(device)
                if max_batch_size is not None and flat_audio.size(0) > max_batch_size:
                    logit_parts = []
                    for start in range(0, flat_audio.size(0), max_batch_size):
                        chunk = flat_audio[start:start + max_batch_size].to(device)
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
                audio, batch_labels = batch
                audio, batch_labels = audio.to(device), batch_labels.to(device)
                _, logits = model(audio)
            loss = criterion(logits, batch_labels)
            if score_mode == "llr":
                batch_scores = logits[:, 1] - logits[:, 0]
            else:
                batch_scores = torch.softmax(logits, dim=1)[:, 1]
            total_loss += loss.item() * batch_labels.size(0)
            correct += (logits.argmax(dim=1) == batch_labels).sum().item()
            total += batch_labels.size(0)
            labels.extend(batch_labels.cpu().tolist())
            scores.extend(batch_scores.cpu().tolist())
    threshold = 0.0 if score_mode == "llr" else 0.5
    return total_loss / total, correct / total, classification_metrics(labels, scores, threshold=threshold)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--arm", choices=("M1", "M2"),
                        help="Apply the versioned AASIST-L fine-tuning protocol")
    parser.add_argument("--channel-train", type=Path, action="append", default=[])
    parser.add_argument("--selection-metric", choices=("accuracy", "eer"), default="accuracy")
    parser.add_argument("--best-eer", action="store_true",
                        help="Save checkpoint on lowest dev_eer even when --arm is set")
    parser.add_argument("--lr-scheduler", choices=("none", "cosine"), default="none")
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=0.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--freq-aug", action="store_true",
                        help="Enable frequency masking augmentation during training when model supports it")
    parser.add_argument("--rawboost-algo", type=int, choices=range(0, 6), default=0,
                        help="RawBoost waveform augmentation algorithm (0=disabled, 1..5)")
    parser.add_argument("--gain-jitter-db", type=float, default=0.0,
                        help="Symmetric random gain jitter in dB during training (0=disabled)")
    parser.add_argument("--multi-crop-eval", action="store_true",
                        help="Average raw logits across up to 3 overlapping windows on long dev clips")
    parser.add_argument("--score-mode", choices=("softmax", "llr"), default="softmax")
    parser.add_argument("--drop-last", action="store_true",
                        help="Drop incomplete last train batch when dataset exceeds batch size")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args()
    protocol = experiment_settings() if args.arm else None
    arm = protocol["arms"][args.arm] if protocol else None
    if arm:
        if args.batch_size is not None or args.epochs is not None:
            parser.error("The experiment arm fixes batch size and optimizer steps")
        if args.seed is None:
            args.seed = protocol["seeds"][0]
        if args.seed not in protocol["seeds"] or config_fingerprint(args.config) != protocol["base_config_fingerprint"]:
            parser.error("The experiment requires a protocol seed and the original AASIST-L config")
        verify_initial_weights(args.weights, protocol)
        args.selection_metric = arm["selection_metric"]
    if args.best_eer:
        args.selection_metric = "eer"
    if bool(args.channel_train) != (args.arm == "M2"):
        parser.error("Pass channel training manifests for M2 only")
    if args.seed is None:
        args.seed = 1234
    if any(value is not None and value < 1 for value in (args.batch_size, args.epochs)):
        parser.error("Batch size and epochs must be positive")
    if not (0.0 <= args.warmup_ratio < 1.0):
        parser.error("--warmup-ratio must be in [0.0, 1.0)")
    if args.grad_clip < 0.0:
        parser.error("--grad-clip must be non-negative")
    if not (0.0 <= args.label_smoothing < 1.0):
        parser.error("--label-smoothing must be in [0.0, 1.0)")
    if args.gain_jitter_db < 0.0:
        parser.error("--gain-jitter-db must be non-negative")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.output is None:
        architecture = config["model_config"]["architecture"]
        args.output = PATHS["runs"] / architecture
    elif not args.output.is_absolute():
        args.output = ROOT / args.output
    records = load_manifest(args.manifest, ("train", "dev"))
    if arm:
        require_clean_development(records["train"])
        require_clean_development(records["dev"])
    if args.arm == "M2":
        records["train"] = channel_training_rows(
            records["train"], args.channel_train, args.seed, arm["training_views"][1:],
        )
    if any({row["label"] for row in rows} != {0, 1} for rows in records.values()):
        parser.error("Train and dev must each contain both classes")
    args.output.mkdir(parents=True, exist_ok=False)
    print(f"output={args.output.resolve()}")
    if args.device == "auto":
        device_name = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
    else:
        device_name = args.device
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA istendi ancak kullanılabilir bir CUDA cihazı yok")
    if device_name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS istendi ancak kullanılabilir bir Apple GPU yok")
    device = torch.device(device_name)
    print(f"device={device}")
    model = build_model(config, device)
    if args.weights:
        model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))

    batch_size = arm["batch_size"] if arm else args.batch_size or config["batch_size"]
    epochs = args.epochs or config["num_epochs"]
    samples = config["model_config"]["nb_samp"]
    train_ds = TurkishAudioDataset(
        records["train"],
        samples,
        True,
        rawboost_algo=args.rawboost_algo,
        gain_jitter_db=args.gain_jitter_db,
        seed=args.seed,
    )
    dev_ds = TurkishAudioDataset(
        records["dev"],
        samples,
        False,
        multi_crop=args.multi_crop_eval,
    )
    train_drop_last = bool(args.drop_last and len(train_ds) > batch_size)
    loaders = {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            drop_last=train_drop_last,
            num_workers=0,
        ),
        "dev": DataLoader(
            dev_ds,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=0,
            collate_fn=collate_multicrop if args.multi_crop_eval else None,
        ),
    }
    counts = torch.bincount(torch.tensor([r["label"] for r in records["train"]]), minlength=2)
    weights = (counts.sum() / (2 * counts.clamp_min(1))).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["optim_config"]["base_lr"],
                                  weight_decay=config["optim_config"]["weight_decay"])
    best_accuracy = -1.0
    best_eer: float | None = None
    best_score = float("-inf")
    checkpoint_steps = 0
    history = []
    step_budget = arm["optimizer_steps"] if arm else None
    steps = 0
    batches_per_epoch = len(loaders["train"])
    if step_budget is not None:
        epochs = (step_budget + batches_per_epoch - 1) // batches_per_epoch
    total_steps = step_budget if step_budget is not None else epochs * batches_per_epoch
    scheduler = None
    if args.lr_scheduler == "cosine":
        base_lr = float(config["optim_config"]["base_lr"])
        lr_min = float(config["optim_config"].get("lr_min", 0.0))
        lr_min_ratio = max(0.0, min(1.0, lr_min / base_lr)) if base_lr > 0.0 else 0.0
        scheduler = build_cosine_scheduler(
            optimizer,
            total_steps=total_steps,
            warmup_ratio=args.warmup_ratio,
            lr_min_ratio=lr_min_ratio,
        )
    for epoch in range(1, epochs + 1):
        batches = batches_per_epoch if step_budget is None else min(batches_per_epoch, step_budget - steps)
        train_loss, train_accuracy = run_epoch(
            model,
            loaders["train"],
            criterion,
            device,
            optimizer,
            max_batches=batches,
            scheduler=scheduler,
            grad_clip=args.grad_clip,
            freq_aug=args.freq_aug,
        )
        steps += batches
        if args.selection_metric == "eer" or args.multi_crop_eval:
            dev_loss, dev_accuracy, dev_metrics = evaluate(
                model,
                loaders["dev"],
                criterion,
                device,
                score_mode=args.score_mode,
                multi_crop=args.multi_crop_eval,
                max_batch_size=batch_size,
            )
            dev_eer = dev_metrics["eer"]
            selection_score = -dev_eer if args.selection_metric == "eer" else dev_accuracy
        else:
            dev_loss, dev_accuracy = run_epoch(model, loaders["dev"], criterion, device)
            dev_eer = None
            selection_score = dev_accuracy
        eer_msg = f" dev_eer={dev_eer:.4f}" if dev_eer is not None else ""
        print(f"epoch={epoch:03d} train_loss={train_loss:.4f} train_acc={train_accuracy:.4f} "
              f"dev_loss={dev_loss:.4f} dev_acc={dev_accuracy:.4f}{eer_msg}")
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "dev_loss": dev_loss,
            "dev_accuracy": dev_accuracy,
            "dev_eer": dev_eer,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "optimizer_steps": steps,
        })
        best_accuracy = max(best_accuracy, dev_accuracy)
        if dev_eer is not None and math.isfinite(dev_eer):
            best_eer = dev_eer if best_eer is None else min(best_eer, dev_eer)
        if args.best_eer:
            save_checkpoint = math.isfinite(selection_score) and selection_score >= best_score
        elif arm:
            save_checkpoint = steps == step_budget
        else:
            save_checkpoint = selection_score >= best_score
        if save_checkpoint:
            best_score = selection_score
            checkpoint_steps = steps
            torch.save(model.state_dict(), args.output / "best.pth")
    checkpoint_path = args.output / "best.pth"
    if not checkpoint_path.is_file():
        raise RuntimeError(
            f"No checkpoint was saved to {checkpoint_path} "
            f"(selection_metric={args.selection_metric}, epochs={epochs}); "
            "validation scores may all be NaN or step budget was not reached"
        )
    checkpoint_selection = (
        "best_dev_eer" if args.best_eer else ("fixed_step" if arm else "best_dev")
    )
    (args.output / "metrics.json").write_text(json.dumps({
        "config": portable_path(args.config),
        "manifest": portable_path(args.manifest),
        "manifest_sha256": sha256(args.manifest),
        "device": str(device),
        "epochs": epochs,
        "seed": args.seed,
        "selection_metric": args.selection_metric,
        "checkpoint_selection": checkpoint_selection,
        "batch_size": batch_size,
        "best_dev_accuracy": best_accuracy,
        "best_dev_eer": best_eer,
        "optimizer_steps": steps,
        "checkpoint_optimizer_steps": checkpoint_steps,
        "checkpoint_sha256": sha256(checkpoint_path),
        "experiment": protocol["version"] if protocol else None,
        "arm": args.arm,
        "initial_checkpoint_sha256": sha256(args.weights) if args.weights else None,
        "channel_train_manifest_sha256": {
            portable_path(path): sha256(path) for path in args.channel_train
        },
        "best_eer": args.best_eer,
        "lr_scheduler": args.lr_scheduler,
        "warmup_ratio": args.warmup_ratio,
        "grad_clip": args.grad_clip,
        "label_smoothing": args.label_smoothing,
        "freq_aug": args.freq_aug,
        "rawboost_algo": args.rawboost_algo,
        "gain_jitter_db": args.gain_jitter_db,
        "multi_crop_eval": args.multi_crop_eval,
        "score_mode": args.score_mode,
        "drop_last": args.drop_last,
        "history": history,
    }, indent=2) + "\n", encoding="utf-8")
    summary = build_run_summary(
        config_path=args.config,
        manifest_path=args.manifest,
        checkpoint_path=args.output / "best.pth",
        command=sys.argv,
        device=str(device),
        seed=args.seed,
        arm=args.arm,
        extra={
            "experiment": protocol["version"] if protocol else None,
            "initial_checkpoint_sha256": sha256(args.weights) if args.weights else None,
            "channel_train_manifest_sha256": {
                portable_path(path): sha256(path) for path in args.channel_train
            },
        },
    )
    write_run_summary(args.output, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
