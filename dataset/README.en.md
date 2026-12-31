# Datasets

> 🌐 **Language / Dil:** [Türkçe](README.md) | **English**

In a standalone repository clone, data and manifests live under `dataset/`.
Before running scripts that read datasets or manifests, verify the active paths
with `python scripts/project_paths.py data` and
`python scripts/project_paths.py manifests`. Local audio files and manifests
are not distributed via Git.

## Data sources

| Folder | Type | Usage | License / Access |
|---|---|---|---|
| `commonvoice_28_tr_full/` | Real | Full Common Voice 28.0 TR export (**65,270** WAVs, 1,704 speakers); **Protocol v5** human speech source | CC0-1.0 (Mozilla Data Collective; manual download, speaker cloning prohibited) |
| `Real-TurnTurk/` *(raw)* | Real | Verified 6-speaker (`p01`–`p06`) natural Turkish speech; **Protocol v5** and external control source | Provider license/terms of use (manual placement) |
| `commonvoice_27_tr_fixed/` | Real | Human speech source for the historical speaker-disjoint experiment (64,808 WAVs; not used in Protocol v5) | CC0-1.0 (historical Mozilla Common Voice archive; manual download) |
| `commonvoice_17_tr_fixed/` | Real | Legacy workflow human speech source (no `client_id`) | CC0-1.0 / Hugging Face (`ysdede/commonvoice_17_tr_fixed`; automated, historical) |
| `FLEURS_TR/` | Real | Human speech and external evaluation (excluded from Protocol v5 train/dev/test) | CC BY 4.0 (`google/fleurs` `tr_tr`; automated) |
| `MLAAD/` | Synthetic | Cross-TTS generator diversity | Provider / research terms (`mueller91/MLAAD` `fake/tr`; automated, `--limit`/`--full`) |
| `girenit-tts-tr-synthetic/` | Synthetic | Turkish TTS samples | Provider terms (`girenit/girenit-tts-tr-synthetic`; automated) |
| `Synthetic_Turkish_TTS_Data/` | Synthetic | Parquet-based TTS dataset | Provider terms (`Anilosan15/Synthetic_Turkish_TTS_Data`; automated) |
| `turkic_languages_model/` | Auxiliary ASR | Optional; not a spoofing class | Provider terms (optional Google Drive archive) |

Automated downloading is supported on all three platforms:

```bash
# macOS Apple Silicon
bash setup-macos.sh --mode All --mlaad-limit 20

# Linux x86_64/arm64
bash setup-linux.sh --mode All --mlaad-limit 20
```

```powershell
# Windows 10/11 x64
.\setup-windows.ps1 -Mode All -MlaadLimit 20
```

For manual setup, place files obtained from the data providers into the
corresponding folders. Review each provider's license, attribution, access,
and redistribution terms independently.

For speaker-disjoint experiments, export the official Common Voice archive
including `clips/` and TSV metadata files:

```bash
python scripts/download_commonvoice_tr.py \
  --source-dir /path/to/cv-corpus-tr \
  --output "$(python scripts/project_paths.py data)/commonvoice_28_tr_full" \
  --all \
  --require-speaker-id
```

### Current Protocol v5 and Common Voice 28.0 TR Full Export

Protocol v5 (`scripts/prepare_turkish_protocol_v5.py`) builds **4,132 clips**
(`train` 2,200, `dev` 626, `test` 1,306) from the full Common Voice 28.0 TR
export (`commonvoice_28_tr_full`, **65,270** WAVs, 1,704 unique speakers,
0 split overlap), `Real-TurnTurk`, and synthetic sources (`MLAAD`,
`girenit-tts-tr-synthetic`). All recordings are RMS-normalized to 16 kHz mono
`PCM_16`, balanced across 2.5–8.0 s duration bins, and `FLEURS_TR` is excluded.

```bash
python scripts/download_commonvoice_tr.py \
  --source-dir "$(python scripts/project_paths.py raw)/commonvoice_28_tr_archive" \
  --output "$(python scripts/project_paths.py data)/commonvoice_28_tr_full" \
  --all \
  --require-speaker-id \
  --provenance "$(python scripts/project_paths.py manifests)/protokol-v5/commonvoice_28_full_provenance.jsonl"
```

### Historical Common Voice 27.0 Turkish workflow

Common Voice 27.0 outputs (`commonvoice_27_tr_fixed`, 64,808 WAVs) are retained
for historical reference and are never mixed with CV28/Protocol v5 files. The
commands below generate the historical local manifest once the raw Common Voice
27 archive is placed under `commonvoice_27_tr_source/` inside the active raw
data root.

```bash
python scripts/download_commonvoice_tr.py \
  --source-dir "$(python scripts/project_paths.py raw)/commonvoice_27_tr_source" \
  --output "$(python scripts/project_paths.py data)/commonvoice_27_tr_fixed" \
  --all \
  --require-speaker-id

python scripts/create_turkish_manifest.py \
  --root "$(python scripts/project_paths.py data)" \
  --exclude-source commonvoice_17_tr_fixed \
  --group-disjoint \
  --output "$(python scripts/project_paths.py manifests)/turkish_speaker_disjoint_manifest_commonvoice27.jsonl"

python scripts/validate_manifest.py \
  "$(python scripts/project_paths.py manifests)/turkish_speaker_disjoint_manifest_commonvoice27.jsonl" \
  --require-speaker-id \
  --group-disjoint
```

A total of 64,808 recordings were exported as WAV from this archive. The legacy
`commonvoice_17_tr_fixed` copy was excluded from the historical group-disjoint
manifest because it lacks `client_id`. The final manifest contains 76,707
records with zero overlap of defined group identifiers across splits. For
FLEURS, grouping relies on utterance/sample IDs; consequently, this manifest
cannot certify independent speaker testing across all sources including FLEURS.

## Manifest generation

```bash
python scripts/create_turkish_manifest.py \
  --root "$(python scripts/project_paths.py data)" \
  --output "$(python scripts/project_paths.py manifests)/turkish_manifest.jsonl" \
  --extract-archives
```

Depending on the data source, manifest entries contain `path`, `label`, `split`,
and optional `generator`/metadata fields. In this project:

- `label=1`: genuine human speech
- `label=0`: synthetic/spoofed speech

Before training, verify that the manifest contains `train`, `dev`, and `test`
splits along with both classes. For an unseen-generator experiment:

```bash
python scripts/create_turkish_manifest.py \
  --holdout-generator OmniVoice
```

## Channel and codec variants

Telephone channel simulation:

```bash
python scripts/create_phone_channel_manifest.py
```

Real codec variants require FFmpeg:

```bash
python scripts/create_real_codec_manifest.py \
  --input-manifest "$(python scripts/project_paths.py manifests)/turkish_manifest.jsonl" \
  --output-manifest "$(python scripts/project_paths.py manifests)/turkish_opus_manifest.jsonl" \
  --output-dir "$(python scripts/project_paths.py channels)/real_codec_opus" \
  --codec opus
```

When an encoder is unavailable, the codec script does not silently fall back to
another codec; it reports the error explicitly.
