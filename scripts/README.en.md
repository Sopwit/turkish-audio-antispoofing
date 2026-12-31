# Script catalog

> 🌐 **Language / Dil:** [Türkçe](README.md) | **English**

All commands are run from the repository root. Activate the virtual environment
after installation before running Python scripts. Scripts do not commit
datasets, model weights, or experiment outputs to Git.

## Setup

| Script | Platform | Purpose |
|---|---|---|
| [`../setup-macos.sh`](../setup-macos.sh) | macOS Apple Silicon | Interactive menu or flag-driven macOS environment and dataset setup (Python 3.14) |
| [`../setup-windows.ps1`](../setup-windows.ps1) | Windows 10/11 x64 | Interactive menu or flag-driven Windows environment and dataset setup (Python 3.14) |
| [`../setup-linux.sh`](../setup-linux.sh) | Linux x86_64/arm64 | Interactive menu or flag-driven Linux environment, CPU/CUDA PyTorch, and dataset setup (Python 3.11–3.14) |
| [`install-macos.sh`](install-macos.sh) | macOS | Detailed Python, dependency, and weight installation |
| [`install-windows.ps1`](install-windows.ps1) | Windows | Detailed installation and dataset options |
| [`check_repository.py`](check_repository.py) | All platforms | Repository and manifest quality checks |
| [`validate_manifest.py`](validate_manifest.py) | All platforms | Split, speaker leakage, and class balance validation |
| [`project_paths.py`](project_paths.py) | All platforms | Resolves data, manifest, weight, and run paths for split workspaces and standalone clones |

```bash
python3 scripts/check_repository.py
```

## Data preparation

| Script | Purpose |
|---|---|
| [`create_turkish_manifest.py`](create_turkish_manifest.py) | Generates a Turkish JSONL manifest from dataset directories |
| [`download_commonvoice_tr.py`](download_commonvoice_tr.py) | Exports Common Voice TR recordings as WAV files |
| [`download_mlaad_tr.py`](download_mlaad_tr.py) | Downloads MLAAD Turkish folders with a per-folder limit or in full |
| [`create_phone_channel_manifest.py`](create_phone_channel_manifest.py) | Produces 8 kHz/G.711 telephone channel simulations |
| [`create_real_codec_manifest.py`](create_real_codec_manifest.py) | Produces GSM/AMR-NB/Opus codec variants via FFmpeg |
| [`prepare_real_turnturk.py`](prepare_real_turnturk.py) | Generates a bona-fide-only external evaluation manifest from Real-TurnTurk recordings |
| [`prepare_turkish_benchmark.py`](prepare_turkish_benchmark.py) | Builds the balanced, duration-matched Turkish telephone-channel benchmark v1 manifest (historical) |
| [`prepare_turkish_protocol_v2.py`](prepare_turkish_protocol_v2.py) | Builds version 2 inventory and development manifests with verified speaker metadata (historical) |
| [`audit_metadata_shortcut.py`](audit_metadata_shortcut.py) | Audits `source`, duration, and file-format metadata shortcuts in manifests (P0 scientific control) |
| [`audit_protocol_metadata.py`](audit_protocol_metadata.py) | Reproducibly reports `train->dev`/`train->test` metadata shortcuts for single-manifest protocols (v2/v3/v4/v5) |
| [`prepare_turkish_protocol_v3.py`](prepare_turkish_protocol_v3.py) | Builds the 16 kHz RMS-normalized, duration-balanced Protocol v3 manifest from CV27 + Real-TurnTurk + synthetic sources |
| [`prepare_turkish_protocol_v4.py`](prepare_turkish_protocol_v4.py) | Builds the 16 kHz RMS-normalized, duration-balanced Protocol v4 manifest from CV28 + Real-TurnTurk + synthetic sources (historical; 64,555 CV28 export) |
| [`prepare_turkish_protocol_v5.py`](prepare_turkish_protocol_v5.py) | Builds the 16 kHz RMS-normalized, duration-balanced Protocol v5 manifest from the full CV28 export (`commonvoice_28_tr_full`, 65,270) + Real-TurnTurk + synthetic sources |
| [`protocol_core.py`](protocol_core.py) | Core signal-processing (VAD, comfort noise, 7.2 kHz LPF, RMS), speaker-repartitioning, stratified sampling, and audit utilities for Protocol v6 |
| [`prepare_turkish_protocol_v6.py`](prepare_turkish_protocol_v6.py) | Builds shortcut-hardened, speaker-diversified Protocol v6 manifests using `scripts/config/protocol-v6.json` (CV28 speaker repartitioning + `Synthetic_Turkish_TTS_Data`, keeping `Real-TurnTurk`/`FLEURS_TR` external) |

Recommended sequence:

```bash
python scripts/create_turkish_manifest.py --root "$(python scripts/project_paths.py data)" --extract-archives
python scripts/validate_manifest.py "$(python scripts/project_paths.py manifests)/turkish_manifest.jsonl"
python scripts/create_phone_channel_manifest.py
```

`create_turkish_manifest.py` options:

```text
--root PATH
--output PATH
--extract-archives
--holdout-generator NAME
--group-disjoint
--exclude-source SOURCE
```

For historical group disjointness, build the manifest using source metadata.
Person-level verification requires the `speaker_roles` field of the newer
schema.

```bash
python scripts/create_turkish_manifest.py \
  --group-disjoint \
  --output "$(python scripts/project_paths.py manifests)/turkish_speaker_disjoint_manifest.jsonl"
python scripts/validate_manifest.py \
  "$(python scripts/project_paths.py manifests)/turkish_speaker_disjoint_manifest.jsonl" \
  --require-speaker-id \
  --group-disjoint
```

Because the legacy Common Voice 17 copy does not include `client_id`, it can be
excluded from this group-disjoint build:

```bash
python scripts/create_turkish_manifest.py \
  --group-disjoint \
  --exclude-source commonvoice_17_tr_fixed \
  --output "$(python scripts/project_paths.py manifests)/turkish_speaker_disjoint_manifest.jsonl"
```

For full coverage, download the official Common Voice archive with `client_id`
from Mozilla Data Collective and re-export with metadata. When `client_id` is
missing, never fabricate synthetic speaker IDs from filenames or acoustic
similarity. Validation of the existing metadata-bearing subset yields
approximately 11,899 records with zero speaker overlap across splits.

Common Voice and MLAAD examples:

```bash
python scripts/download_commonvoice_tr.py --limit 1000
python scripts/download_commonvoice_tr.py --all
python scripts/download_mlaad_tr.py --list
python scripts/download_mlaad_tr.py --model bark --limit 20
python scripts/download_mlaad_tr.py --limit 20
python scripts/download_mlaad_tr.py --full
```

In `download_mlaad_tr.py`, `--limit N` (default `20`) caps the number of files
downloaded from each Turkish TTS folder; `--full` (and backward-compatible
`--all`) downloads all files in the selected or all Turkish folders.

For speaker-disjoint Common Voice, use the official archive downloaded from
Mozilla Data Collective. The archive must contain `clips/`, `train.tsv`,
`dev.tsv`, and `test.tsv`:

```bash
python scripts/download_commonvoice_tr.py \
  --source-dir /path/to/cv-corpus-tr \
  --output "$(python scripts/project_paths.py data)/commonvoice_28_tr_full" \
  --all \
  --require-speaker-id
python scripts/create_turkish_manifest.py \
  --group-disjoint \
  --output "$(python scripts/project_paths.py manifests)/turkish_speaker_disjoint_manifest.jsonl"
python scripts/validate_manifest.py \
  "$(python scripts/project_paths.py manifests)/turkish_speaker_disjoint_manifest.jsonl" \
  --require-speaker-id \
  --group-disjoint
```

The official archive preserves `client_id`, and the exporter carries it into
the manifest as `speaker_id`. Because the existing HF mirror
`ysdede/commonvoice_17_tr_fixed` lacks this field, it is intentionally rejected
when `--require-speaker-id` is set.

A full MLAAD download can be large. If Hugging Face authentication is required,
use `hf auth login` rather than hardcoding tokens into scripts. `gdown` is
installed only for the optional TurkicASR archive requested via `-IncludeASR`;
it is not required for the main Turkish anti-spoofing workflow.

## Training and validation

| Script | Purpose |
|---|---|
| [`run_turkish_pipeline.py`](run_turkish_pipeline.py) | Orchestrates manifest generation, validation, and training |
| [`train_turkish.py`](train_turkish.py) | Trains a single Turkish anti-spoofing model |
| [`aasist_protocol.py`](aasist_protocol.py) | Manages versioned AASIST-L experiment settings, initial weight SHA-256 verification, and paired channel training views |
| [`evaluate_turkish_channels.py`](evaluate_turkish_channels.py) | Freezes a decision threshold on dev (`--freeze`) and evaluates a fixed checkpoint across clean, G.711, and Opus test channels (`--lock`) |
| [`metrics.py`](metrics.py) | Computes EER, ROC-AUC, F1, and classification metrics |
| [`reproducibility.py`](reproducibility.py) | Helpers for relative paths, `run_summary.json`, and deterministic gzip (`mtime=0`) |
| [`aggregate_multiseed.py`](aggregate_multiseed.py) | Computes `mean`, `std`, and 95% confidence intervals from multi-seed evaluation JSONs |
| [`rawboost.py`](rawboost.py) | Pure NumPy/SciPy RawBoost (algorithms 1–5) and telephone-channel waveform augmentations (G.711 μ-law/A-law, bandpass, packet loss) |
| [`stats_eval.py`](stats_eval.py) | Exact McNemar significance testing and stratified cluster bootstrap statistical evaluation utilities |
| [`compare_runs.py`](compare_runs.py) | Generates synchronized Markdown, CSV, and JSON comparison report cards across evaluation runs |
| [`predict.py`](predict.py) | Single-file sliding-window Turkish speech spoof detection CLI with HTML/JSON report output (TÜBİTAK 2209-A jury demo) |
| [`train_xlsr_turkish.py`](train_xlsr_turkish.py) | Fine-tunes XLS-R |
| [`verify_models.py`](verify_models.py) | Verifies local model forward passes |
| [`streaming_audio.py`](streaming_audio.py) | Mono 16 kHz PCM stream windowing and PyTorch scoring module; used by `predict.py` single-file inference and unit tests (not coupled to the training pipeline) |

Pipeline:

```bash
python scripts/run_turkish_pipeline.py \
  --models AASIST \
  --extract-archives \
  --epochs 1 \
  --batch-size 4 \
  --device auto
```

Pipeline models: `AASIST`, `AASIST-L`, `RawNet2`, `RawGAT-ST`, `XLSR`, and
`all`. Useful options:

```text
--manifest PATH
--phone-channel
--holdout-generator NAME
--prepare-only
--skip-verify
--device auto|cpu|cuda|mps
--epochs N
--batch-size N
```

Single model:

```bash
python scripts/train_turkish.py \
  --manifest "$(python scripts/project_paths.py manifests)/turkish_manifest.jsonl" \
  --config aasist-source/config/Turkish_RawNet2.conf \
  --device auto
```

Use `--weights` for initial checkpoint weights, `--output` for the experiment
directory, and `--seed` for reproducibility. `train_turkish.py` consumes only
`train`/`dev` splits; the `test` split is never inspected during training.
`metrics.json` records train and dev loss/accuracy history, selected checkpoint
steps, and manifest/checkpoint summaries. Compute test results in a separate
evaluation run only after checkpoint selection is complete. For threshold
freezing and independent held-out testing under the AASIST-L channel protocol,
use the `evaluate_turkish_channels.py --freeze` and `--lock` steps below.
Default outputs are written under the directory shown by
`python scripts/project_paths.py runs`.

Model verification:

```bash
python scripts/verify_models.py --model all --device cpu
python scripts/verify_models.py --model AASIST --device mps
```

## Platform notes

- macOS Apple Silicon: `auto` may select MPS; fall back to `cpu` if issues occur.
- Windows NVIDIA: requires a compatible NVIDIA driver and CUDA-enabled PyTorch.
- Windows CPU: supported, though training is slow.
- Linux x86_64/arm64: `bash setup-linux.sh` sets up a Python 3.11–3.14
  environment interactively or via flags (`--mode Setup|All|Datasets|MLAAD|Check`,
  `--cv28-archive`, `--cpu-only`); CUDA is auto-detected or CPU PyTorch can be
  selected with `--cpu-only`.

For Turkish experiments, use `run_turkish_pipeline.py` or `train_turkish.py`
instead of the legacy ASVspoof entry point `aasist-source/main.py`.

## AASIST-L telephone channel protocol

> **Historical v2 note:** The `prepare_turkish_protocol_v2.py` example below
> documents the **historical Protocol v2** workflow. For current protocol
> generation, use
> [`prepare_turkish_protocol_v5.py`](prepare_turkish_protocol_v5.py) (full
> Common Voice 28.0 TR + Real-TurnTurk + synthetic sources, 16 kHz
> RMS-normalized and duration-balanced) or, for the newer shortcut-hardened
> version, [`prepare_turkish_protocol_v6.py`](prepare_turkish_protocol_v6.py).
> The `train_turkish.py --arm` workflow (fixed 1,000-step checkpoint saving)
> and the `evaluate_turkish_channels.py --freeze` / `--lock` evaluation flow
> below apply identically to current protocol versions.

`prepare_turkish_protocol_v2.py` (historical) writes an inventory and a
train/dev-only development manifest from source manifests. Always choose a new
output directory. FLEURS is kept outside development. The prior baseline study
is denoted `P0`, and zero-shot evaluation with the original AASIST-L weights is
denoted `M0`.

```bash
manifests="$(python scripts/project_paths.py manifests)"
weights="$(python scripts/project_paths.py weights)/AASIST-L.pth"
config=aasist-source/config/AASIST-L.conf

python scripts/prepare_turkish_protocol_v2.py \
  --inventory "$manifests/turkish_speaker_disjoint_manifest_commonvoice27.jsonl" \
  --development "$manifests/turkish_channel_benchmark_v1.jsonl" \
  --common-voice "$manifests/commonvoice_tr_manifest.jsonl" \
  --external "$manifests/fleurs_tr_harici_test_v1.jsonl" \
  --output-dir "$manifests/protokol-v2"
dev="$manifests/protokol-v2/turkish_channel_development_v2.jsonl"
python scripts/validate_manifest.py "$dev" --splits train dev --exclude-source FLEURS_TR
```

M1 and M2 share the same development manifest, seed, and initial weights. For
M2, generate G.711 μ-law and Opus training views at fresh targets using
`create_real_codec_manifest.py --split train`. Every run uses a fresh output
directory.

```bash
python scripts/train_turkish.py --manifest "$dev" --config "$config" \
  --weights "$weights" --output "$m1_run" --arm M1 --seed 2209 --device cuda
python scripts/train_turkish.py --manifest "$dev" --config "$config" \
  --weights "$weights" --output "$m2_run" --arm M2 --seed 2209 --device cuda \
  --channel-train "$g711_train" --channel-train "$opus_train"
```

After model selection, run the two evaluation invocations separately. `$heldout`
points only to approved independent-protocol test records, while `$g711_test`
and `$opus_test` point to fresh codec copies of those exact test IDs. `$lock`
and `$result` must be new output files. For M0, supply the original published
weights file.

```bash
python scripts/evaluate_turkish_channels.py --freeze --arm M1 --manifest "$dev" \
  --config "$config" --weights "$m1_run/best.pth" --output "$lock"
python scripts/evaluate_turkish_channels.py --lock "$lock" --arm M1 --manifest "$heldout" \
  --config "$config" --weights "$m1_run/best.pth" \
  --g711 "$g711_test" --opus "$opus_test" --output "$result"
```

`validate_manifest.py --speaker-disjoint` requires verified person identifiers
for every required role. Because person-level provenance is missing for current
V2 synthetic TTS candidates, full speaker independence is not certified for V2.

When exporting the raw Common Voice 28.0 archive, pick a destination separate
from existing historical data (`commonvoice_27_tr_fixed`,
`commonvoice_28_tr_fixed`), e.g. `commonvoice_28_tr_full`. Running
`download_commonvoice_tr.py --source-dir ... --all --require-speaker-id --provenance ...`
preserves all 65,270 TSV rows using `csv.QUOTE_NONE` and writes a separate
JSONL provenance file mapping source MP3s and sentence IDs to exported WAV
paths. Cross-check the printed per-TSV counts against the provider dataset card.
