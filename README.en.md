# Turkish Audio Anti-Spoofing

> 🌐 **Language / Dil:** [Türkçe](README.md) | **English**

[![CI](https://github.com/Sopwit/turkish-audio-antispoofing/actions/workflows/python.yml/badge.svg)](https://github.com/Sopwit/turkish-audio-antispoofing/actions/workflows/python.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Status: TÜBİTAK 2209-A Research](https://img.shields.io/badge/Status-T%C3%9CB%C4%B0TAK%202209--A%20Research-blue)

TÜBİTAK 2209-A open research repository for distinguishing genuine (bona fide) human speech (`label=1`) from synthetic/spoofed speech (`label=0`) in Turkish across clean speech and telephony/VoIP codecs (G.711 μ-law, Opus), featuring AASIST, AASIST-L, RawNet2, RawGAT-ST, and XLS-R experiments. It provides reproducible protocol builders, metadata shortcut audits, and frozen-dev-threshold channel evaluation without redistributing raw audio or model weights.

> [!WARNING]
> **SHORTCUT WARNING (`SCI-01` Scientific Limitation):** This project is under active research and development; results have **not** been validated for production or call-center deployment. Because bona fide and synthetic classes in the current **Protocol v5** originate from disjoint data sources, the source-based metadata shortcut score is **`source_only = 1.0000`** (`format_only = 0.5000`, `duration_only ≈ 0.50`). Until paired or source-balanced authorized data from the same source/session/prompt pool is added and `SCI-01` is closed, no result may be presented as **general audio anti-spoofing performance**. See [`docs/ROADMAP.en.md`](docs/ROADMAP.en.md) for the detailed audit table and closure criteria.

## Experimental Pipeline

```mermaid
flowchart LR
    A["Raw Sources (CV28, Real-TurnTurk, MLAAD, TTS)"] --> B["Protocol v5 (16 kHz RMS, Duration-Balanced)"]
    B --> C["Metadata Shortcut Audit"]
    C --> D["Channel Variants (Clean, G.711, Opus)"]
    D --> E["Models (AASIST, RawNet2, RawGAT-ST, XLS-R)"]
    E --> F["Frozen Dev-Threshold Evaluation"]
```

## Data Sources and License Summary

| Source | Class | Provider | License / Terms | Acquisition |
|---|---|---|---|---|
| `commonvoice_28_tr_full` | Bona fide (`label=1`) | Mozilla Data Collective (Common Voice 28.0 TR) | CC0-1.0 (speaker cloning and redistribution restrictions) | Manual download → `--cv28-archive` / `-Cv28Archive` |
| `Real-TurnTurk` | Bona fide (`label=1`) | Verified 6-speaker Turkish speech (`p01`–`p06`) | Provider license and terms of use | Manual placement (Protocol v5 and control) |
| `FLEURS_TR` | Bona fide (`label=1`, external) | `google/fleurs` (`tr_tr`, Hugging Face) | CC BY 4.0 | Automated (setup scripts; external control outside v5) |
| `MLAAD` | Synthetic (`label=0`) | `mueller91/MLAAD` (`fake/tr`, Hugging Face) | Provider / academic research terms | Automated (`download_mlaad_tr.py --limit` / `--full`) |
| `girenit-tts-tr-synthetic` | Synthetic (`label=0`) | `girenit/girenit-tts-tr-synthetic` (Hugging Face) | Provider license terms (HF dataset card) | Automated (setup scripts) |
| `Synthetic_Turkish_TTS_Data` | Synthetic (`label=0`) | `Anilosan15/Synthetic_Turkish_TTS_Data` (Hugging Face) | Provider license terms (HF dataset card) | Automated (setup scripts; for future protocols) |

See [`dataset/README.en.md`](dataset/README.en.md) for detailed directory layout, historical versions (`commonvoice_17_tr_fixed`, `commonvoice_27_tr_fixed`), and manifest generation.

## Quick Start

Clone the repository and run all commands from the repository root:

```bash
git clone https://github.com/Sopwit/turkish-audio-antispoofing.git
cd turkish-audio-antispoofing
```

### Baseline checks without downloading data

Verify the structure of a clean clone and run dependency-free unit tests with Python 3.11+:

```bash
python3 scripts/check_repository.py
python3 -m unittest discover -s tests
```

Tests requiring FFmpeg or model dependencies are skipped when those packages are not installed; GitHub Actions also runs an end-to-end smoke test with FFmpeg and a CPU model environment.

### 1. Set up the experimental environment

Local data, manifest, weight, and experiment paths are resolved by [`project-layout.json`](project-layout.json); in a standalone clone, datasets are stored under `dataset/` and experiment outputs under `experiments/turkish/`. Setup scripts never delete existing files or datasets.

**macOS Apple Silicon** (Python 3.14 — `setup-macos.sh`, interactive menu or flags):

```bash
bash setup-macos.sh
# or non-interactively with flags:
bash setup-macos.sh --mode Setup
bash setup-macos.sh --mode All --mlaad-limit 20
bash setup-macos.sh --mode Datasets --cv28-archive /path/to/commonvoice_28_tr_archive
source "$(python3 scripts/project_paths.py runtime)/.venv-aasist-py314/bin/activate"
```

**Windows 10/11 x64** (Python 3.14 — `setup-windows.ps1`, interactive menu or flags):

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\setup-windows.ps1
# or non-interactively with flags:
.\setup-windows.ps1 -Mode Setup
.\setup-windows.ps1 -Mode All -MlaadLimit 20
.\setup-windows.ps1 -Mode Datasets -Cv28Archive C:\path\to\commonvoice_28_tr_archive
.\.venv-aasist-win-py314\Scripts\Activate.ps1
```

**Linux x86_64/arm64** (Python 3.11–3.14, CPU/CUDA — `setup-linux.sh`, interactive menu or flags):

```bash
bash setup-linux.sh
# or non-interactively with flags (CUDA auto-detected; pass --cpu-only to force CPU):
bash setup-linux.sh --mode Setup
bash setup-linux.sh --mode All --mlaad-limit 20
bash setup-linux.sh --mode Datasets --cv28-archive /path/to/commonvoice_28_tr_archive
# Activate the virtual environment printed at the end of setup (e.g., source .venv/bin/activate)
```

> **Common Voice 28.0 TR note:** The official archive must be downloaded manually from Mozilla Data Collective. Across all three platform scripts, passing `--cv28-archive` / `-Cv28Archive` exports the archive into `commonvoice_28_tr_full` via `download_commonvoice_tr.py --all --require-speaker-id`.

### 2. Prepare datasets and generate manifests

After downloading or placing datasets into the directory printed by `python scripts/project_paths.py data` in compliance with each provider's license terms, generate the manifest:

```bash
python scripts/create_turkish_manifest.py --extract-archives
```

For the current 16 kHz RMS-normalized, duration-balanced protocol, use `scripts/prepare_turkish_protocol_v5.py`. Genuine recordings are labeled `label=1` and synthetic recordings `label=0`.

### 3. Verify models

After activating the virtual environment, verify the forward pass of the local model architectures (AASIST, AASIST-L, RawNet2, RawGAT-ST) without downloading any data:

```bash
python scripts/verify_models.py --device cpu
```

Use `--device mps` on Apple Silicon or `--device cuda` on NVIDIA GPUs.

### 4. Run the Turkish training pipeline

To run manifest preparation, model verification, and training in a single workflow:

```bash
python scripts/run_turkish_pipeline.py \
  --models AASIST \
  --epochs 1 \
  --batch-size 4
```

Use `--models all` to select the `AASIST`, `AASIST-L`, `RawNet2`, `RawGAT-ST`, and `XLSR` arms. Add `--prepare-only` for manifest and protocol preparation only, or `--skip-verify` to skip model verification.

```text
--device auto|cpu|cuda|mps
--phone-channel
--holdout-generator OmniVoice
--prepare-only
--skip-verify
--run-dir <new-output-dir>
```

## Data and Experiment Workflows

Protocol v5 details, metadata shortcut audit tables, and open scientific items are tracked in [`docs/ROADMAP.en.md`](docs/ROADMAP.en.md). See [`scripts/README.en.md`](scripts/README.en.md) for the full CLI option reference.

```bash
# Telephony channel simulation and real codec variant (requires FFmpeg)
python scripts/create_phone_channel_manifest.py
python scripts/create_real_codec_manifest.py \
  --input-manifest "$(python scripts/project_paths.py manifests)/turkish_manifest.jsonl" \
  --output-manifest "$(python scripts/project_paths.py manifests)/turkish_opus_manifest.jsonl" \
  --output-dir "$(python scripts/project_paths.py channels)/real_codec_opus" \
  --codec opus

# MLAAD Turkish subset (partial with --limit, full with --full)
python scripts/download_mlaad_tr.py --list
python scripts/download_mlaad_tr.py --model bark --limit 20
python scripts/download_mlaad_tr.py --full

# XLS-R fine-tuning
python scripts/train_xlsr_turkish.py \
  --manifest "$(python scripts/project_paths.py manifests)/turkish_manifest.jsonl" \
  --epochs 3
```

## Directory Structure

```text
.
├── aasist-source/       # Core model architectures and configuration files
├── dataset/             # Default data directory and guide for standalone clones
├── docs/                # Scientific roadmap (ROADMAP.md / ROADMAP.en.md)
├── experiments/         # Experiment output guide and default run directory
├── scripts/             # Data, protocol, training, audit, and verification scripts
├── setup-linux.sh       # Linux x86_64/arm64 setup entry script
├── setup-macos.sh       # macOS Apple Silicon setup entry script
├── setup-windows.ps1    # Windows 10/11 x64 setup entry script
├── CITATION.cff         # Machine-readable citation metadata
└── Makefile             # Repository quality-check commands
```

## Ethics and Data Usage Principles

- **Defensive research only:** This repository is developed solely to research audio anti-spoofing and synthetic speech detection; it is not designed for unauthorized voice cloning or deceptive content generation.
- **Speaker rights and Common Voice compliance:** In accordance with Common Voice terms of use and research ethics, speaker voices are never cloned, impersonated, or used for speaker identification without explicit consent.
- **No redistribution of raw data or model weights:** Audio recordings, manifests, model weights, checkpoints, and personal/application documents are never stored in or redistributed through Git; users acquire each source directly under its provider's license terms.

## License and Limitations

The root [`LICENSE`](LICENSE) file is distributed under the MIT License; third-party copyright and license notices are preserved in [`NOTICE`](NOTICE) and [`aasist-source/NOTICE`](aasist-source/NOTICE) (the legacy ASVspoof t-DCF implementation is licensed under CC BY-NC-SA 4.0).

- This project does not use ASVspoof datasets; use `scripts/train_turkish.py` or `scripts/run_turkish_pipeline.py` instead of `aasist-source/main.py`.
- No Turkish pretrained weights exist for RawNet2 or RawGAT-ST; retraining on a Turkish manifest is required.
- `AASIST.pth` and `AASIST-L.pth` are initial pretrained weights downloaded by the setup scripts and do not guarantee Turkish detection performance.

## Repository Checks

```bash
make check
make compile
make test
```

## Citation

If you use this repository in your research, please cite [`CITATION.cff`](CITATION.cff) along with the foundational model papers below:

```bibtex
@software{turkish_audio_antispoofing,
  title  = {Türkçe Konuşmalarda Yapay Olarak Üretilmiş Seslerin Derin Öğrenme ile Tespiti},
  author = {Sopwit and {Turkish Audio Anti-Spoofing Contributors}},
  year   = {2026},
  url    = {https://github.com/Sopwit/turkish-audio-antispoofing},
  note   = {TÜBİTAK 2209-A araştırma deposu; bkz. CITATION.cff}
}

@inproceedings{jung2022aasist,
  title     = {AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks},
  author    = {Jung, Jee-weon and Heo, Hee-Soo and Tak, Hemlata and Shim, Hye-jin and Chung, Joon Son and Lee, Bong-Jin and Yu, Ha-Jin and Evans, Nicholas},
  booktitle = {Proc. ICASSP},
  year      = {2022}
}

@inproceedings{tak2021rawnet2,
  title     = {End-to-End anti-spoofing with RawNet2},
  author    = {Tak, Hemlata and Patino, Jose and Todisco, Massimiliano and Nautsch, Andreas and Evans, Nicholas and Larcher, Anthony},
  booktitle = {Proc. ICASSP},
  pages     = {6369--6373},
  year      = {2021}
}

@inproceedings{tak2021rawgatst,
  title     = {End-to-end spectro-temporal graph attention networks for speaker verification anti-spoofing and speech deepfake detection},
  author    = {Tak, Hemlata and Jung, Jee-weon and Patino, Jose and Kamble, Madhu and Todisco, Massimiliano and Evans, Nicholas},
  booktitle = {Proc. ASVspoof Challenge},
  pages     = {1--8},
  year      = {2021}
}
```

## Documentation

- [Scientific Roadmap (`SCI-01`–`SCI-04`)](docs/ROADMAP.en.md)
- [Script Catalog](scripts/README.en.md)
- [Datasets and Licenses](dataset/README.en.md)
- [Experiment Outputs](experiments/README.en.md)
- [Contributing Guide](CONTRIBUTING.en.md)
- [Security Policy](SECURITY.en.md)
