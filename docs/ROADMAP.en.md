# Turkish Audio Anti-Spoofing — Roadmap

> 🌐 **Language / Dil:** [Türkçe](ROADMAP.md) | **English**

**Last updated:** December 31, 2026  
**Scope:** Current project status, open scientific items, data/licensing decisions, and engineering backlog are tracked exclusively in this document. Older planning notes, logs, references, and reports have been consolidated into this roadmap and retired.

> **Status:** Active research and development. Results have **not** been validated for production or call-center deployment.
>
> **SHORTCUT WARNING:** Until open item `SCI-01` is closed, no result may be presented as "general audio anti-spoofing performance." In the current Protocol v5, bona fide and synthetic classes come from disjoint sources, resulting in `source_only = 1.0000`. Consequently, every experiment report must include the metadata shortcut table and this warning.

| v5 condition | `source_only` | `format_only` | `duration_only` | `acoustic_metadata` |
| --- | ---: | ---: | ---: | ---: |
| `dev_clean` | 1.0000 | 0.5000 | 0.5064 | 0.5064 |
| `test_clean` | 1.0000 | 0.5000 | 0.5015 | 0.5015 |
| `test_g711` | 1.0000 | 0.5000 | 0.5015 | 0.5015 |
| `test_opus` | 1.0000 | 0.5000 | 0.5015 | 0.5015 |

## 1. Invariant Rules

- **Label convention:** `label=1` is bona fide (real), `label=0` is synthetic (spoof).
- **Source separation:** `source` and `generator` fields are never conflated; metadata shortcut audits are executed independently for every protocol version.
- **Data and permissions:** No new data source is downloaded or added to training/testing without a documented license/permission record. Per Common Voice terms, speaker voices are never cloned or impersonated.
- **Public repository hygiene:** Datasets, raw audio, manifests, checkpoints, model weights, experiment outputs, personal/application documents, tokens/API keys, and machine-specific absolute paths are never committed to the repository.
- **Reproducibility:** Every new experiment uses a new output directory and every new report uses a new file; existing manifests and results are never overwritten. Runs record code commit hash, manifest SHA-256, random seed, device, and threshold.
- **Evaluation:** Test results are computed with thresholds frozen on `dev`; class-directional metrics (`real_false_alarm_rate`, `spoof_miss_rate`, `spoof_recall`, `EER`, `ROC-AUC`, `balanced_accuracy`) are reported separately.
- **Closure:** An item is closed only when acceptance criteria are satisfied with evidence; if data or authorization is unavailable, the item remains open.
- **Versioning and repository discipline:** History-rewriting operations (`--force`, `--mirror`) are never used on `main`; every code or documentation update passes repository checks and is committed cleanly.

## 2. Current Baseline Status

| Area | Status |
| --- | --- |
| Code and tests | 32/32 unit tests passing; `scripts/check_repository.py` passing |
| Python environment | Local reference snapshot: Python 3.14.11, torch 2.16.0, transformers 5.27.1, MPS enabled (102-package local freeze; portable dependencies listed in `requirements.txt`) |
| Model verification | AASIST, AASIST-L, RawNet2, and RawGAT-ST weights loaded and verified on CPU |
| Common Voice 28 TR | Full export: 65,270 WAVs (`train` 41,559, `validation` 11,833, `test` 11,878), 1,704 speakers, 0 split overlap |
| Protocol v3/v4 | Historical; v4 relies on the earlier 64,555-clip CV28 export |
| Protocol v5 (final candidate) | 4,132 clips (`train` 2,200, `dev` 626, `test` 1,306), balanced classes, 16 kHz mono PCM_16 RMS-normalized, exact duration-bin balance, FLEURS excluded. *Note:* `protokol-v5` contains `0` rows from `Synthetic_Turkish_TTS_Data` (due to a non-recursive Parquet glob in `prepare_turkish_protocol_v3.py`; fixed in code for future protocol versions while keeping existing v5 unchanged). |
| Channel manifests | v5 G.711 μ-law and Opus `train`/`test` views prepared |
| Metadata audit | `format_only=0.5000`, `duration_only=0.5015` (test) / `0.5064` (dev), but `source_only=1.0000`; `SCI-01` remains open |
| Pilot run | M1, seed 2209, 1,000 optimizer steps completed; does not count toward `SCI-03` because the working tree was `git dirty` |
| Open items | `SCI-01`, `SCI-02`, `SCI-03`, `SCI-04` (`DATA-01` closed on December 31, 2026) |

## 3. Priority Order and Open Items

| Priority | Item | Status | Prerequisite / Blocker |
| ---: | --- | --- | --- |
| 1 | `SCI-01` — resolve source/label confounding | Open (P0) | No authorized paired or source-balanced two-class dataset from the same source/session/prompt pool |
| 2 | `SCI-04` — independent two-class telephony/call-center test | Open (P1) | No authorized two-class real telephony/call-center test set |
| 3 | `DATA-01` — CV27/CV28 scope decision | Closed (P1) | December 31, 2026: CV27 discrepancy left historical; decision made to proceed with CV28 full export (`65,270`) and v5 |
| 4 | `SCI-03` — final multi-seed runs | Deferred to end (P1) | `SCI-01` direction and clean working tree |
| 5 | `SCI-02` — final evaluation | Last (P1) | `SCI-01`, `SCI-03`, and `SCI-04` outcomes |
| 6 | Research and engineering backlog | Open (P2) | Prioritized after `SCI-01`–`SCI-04` |
| 7 | Productization options | Conditional (P2) | Only if a productization decision is made |

## 4. Phases

### Phase A — `SCI-01`: Paired Data and Shortcut Closure (P0)

**Goal:** Eliminate the 1-to-1 confounding between class label and data source; build a new protocol version using authorized paired bona fide/spoof data from the same source/session/prompt pool—or two-class data under the same `source`—achieving `source_only <= 0.65`.

An external dataset survey conducted on December 31, 2026 found no directly usable, openly licensed Turkish paired dataset. Candidates:

- **Ulutas et al. 2026 Turkish call-center dataset:** Paper is CC-BY 4.0; describes 2,758 WAVs (2,008 bona fide / 87 speakers + 750 spoof). Data access, dataset license, whether recordings come from real telephone lines, and whether samples are paired remain unverified. Written confirmation from the authors is required.
- **TR-Spoof:** CV19-based, text-parallel, speaker-disjoint design; however, no license is published, audio is not distributed, and reproduction requires CV19 plus multiple TTS environments. Valuable as a methodological reference; usage requires written author permission and an ethics/CV-terms review.
- **ThinkVoice-Santral:** CC-BY 4.0; 10 speakers, 104 telephone role-play calls, bona fide class only. Paired spoof generation would require explicit participant consent for voice cloning, which is not verified.
- **Custom controlled paired dataset:** Genuine recordings from volunteer speakers with informed consent/ethics approval, paired with spoofed samples for the same speakers/prompts using authorized open TTS generators. Scientifically the cleanest path; requires recording, approvals, and budget.
- **Common Voice 28:** Current v5 bona fide source; because its terms prohibit speaker cloning and redistribution, paired spoofs will not be generated by cloning CV28 speakers.

Open tasks:

- [ ] Select an external data path: contact Ulutas et al. authors, inquire about TR-Spoof license/permission, produce a custom paired dataset, or pursue the conditional ThinkVoice path.
- [ ] Document the license/permission record for the selected source; do not start downloading or generating data without approval.
- [ ] Build a new protocol version (proposed: v6) and new channel manifests with the paired/source-balanced data; never overwrite v5 files.
- [ ] Run manifest validation and metadata shortcut audits across clean, G.711, and Opus conditions.
- [ ] Meet acceptance criteria: `source_only <= 0.65`, `format_only <= 0.60`, `duration_only ≈ 0.50`; `shortcut_warning` must clear. Otherwise, the SHORTCUT WARNING remains mandatory in all reports and this item stays open.
- [ ] Write the outcome report including the metadata shortcut table and close the item only with evidence.

### Phase B — `SCI-04`: Independent Two-Class Telephony/Call-Center Test (P1)

**Goal:** Acquire a licensed/authorized real telephony/VoIP/call-center test set containing both bona fide and synthetic classes from unseen speakers, fully independent of train/dev and existing external test sets.

Candidates:

- **Ulutas et al. 2026:** Primary candidate; to be evaluated if real call-center/telephony capture, two classes, authorization, and independence are verified.
- **ThinkVoice-Santral:** Contains bona fide speech only; insufficient on its own to close two-class `SCI-04`, though potentially useful as an auxiliary external control for real-telephony false alarm rates.
- **Institutional/university call-center collaboration:** Authorized genuine recordings + authorized synthetic counterparts from the same speakers; requires ethics committee approval and KVKK (Turkish Personal Data Protection Law) consent workflow.

Open tasks:

- [ ] Obtain written access/license information from candidate sources and verify real telephony/call-center capture and two-class coverage.
- [ ] Acquire the authorized two-class test set (recommended: at least 100 clips per class, balanced duration).
- [ ] Document the license/permission record.
- [ ] Generate the manifest with `schema_version`, `split: test`, `label`, `source`, `channel`, verified `speaker_roles`, `groups`, `clip_id`, and `duration_s`.
- [ ] Verify with `validate_manifest.py` and `speaker_audit`.
- [ ] Evaluate with the threshold frozen on v5 `dev`; if needed, extend `evaluate_turkish_channels.py` for two-class external testing and add unit tests.
- [ ] Write the evaluation report; do not close the item without data and authorization.

### Phase C — `DATA-01`: CV27/CV28 Scope Decision (P1)

The official CV27 archive is no longer accessible; the 395-clip discrepancy could not be directly verified. The full CV28 export (`65,270`) and Protocol v5 are designated as the final baseline candidate; CV27 and the earlier `commonvoice_28_tr_fixed` (64,555) are retained strictly as historical artifacts.

- [x] Scope decision made (December 31, 2026): the 395-clip CV27 discrepancy is treated as unverified and left historical; CV28 full export (`65,270`) and Protocol v5 are fixed as the baseline candidate.
- [x] Decision recorded with date and rationale; CV27 and CV28 are never conflated as the same release, and historical files are not overwritten.

### Phase D — `SCI-03`: Final Multi-Seed Runs (Deferred to End)

**Prerequisite:** `SCI-01` direction resolved or final protocol (v5 or its successor) formally accepted; the existing pilot run does not count toward `SCI-03`.

**Audit note (`--arm` checkpointing):** `train_turkish.py --arm` mode uses fixed-step checkpointing (`checkpoint_optimizer_steps == 1000`) rather than best-EER selection.

- [ ] Run a total of 6 training runs in fresh directories for M1 (`clean`) and M2 (`clean`, `real_g711_mulaw`, `real_opus`) across seeds `2209`, `2210`, and `2211` (batch size 8, 1,000 optimizer steps, `--arm` fixed-step checkpointing).
- [ ] Record a clean working tree, identical environment, code commit hash, and manifest hashes for every run.
- [ ] Freeze the threshold on `dev` for each run and evaluate test, channel, and external bona fide sets with that locked threshold.
- [ ] Aggregate M1 and M2 summaries (`mean ± std` and 95% confidence intervals) using `aggregate_multiseed.py`.
- [ ] Write the report: manifest hashes, commit hash, seeds, device, metadata shortcut table, and—if `SCI-01` remains open—the mandatory SHORTCUT WARNING.
- [ ] Close the item once all 6 runs, summaries, and report are complete.

### Phase E — `SCI-02`: Final Evaluation (Last)

**Prerequisite:** `SCI-01`, `SCI-03`, and `SCI-04` must be complete.

**Audit note (external test overlap):** `real_turnturk_harici_test_v1.jsonl` (120 clips) overlaps with `protokol-v5` speakers (40/120 clips come from `v5 train` speakers `p01`/`p06`). Therefore, the only truly external bona fide control currently available for `protokol-v5` is `fleurs_tr_harici_test_v1.jsonl`.

- [ ] Run the final evaluation across the new protocol, 3-seed M1/M2 arms, channel conditions, and the independent two-class telephony test set.
- [ ] Report explicit class-directional metrics: `real_false_alarm_rate`, `spoof_miss_rate`, `spoof_recall`, `speaker_macro_false_alarm` (where applicable), `EER`, `ROC-AUC`, `balanced_accuracy`, and `external_real` FLEURS and Real-TurnTurk false alarm rates.
- [ ] Compare historical high false alarm rates (clean 36.62%; G.711 92.25%; Opus 95.12%; FLEURS 72.54%; Real-TurnTurk 82.50%) against the new results.
- [ ] Make production/call-center claims only if the new results reach acceptable levels and target thresholds are formally approved.
- [ ] Write the final report and close the item.

## 5. Research and Engineering Backlog (P2)

These items are not verified code defects; they will be prioritized after `SCI-01`–`SCI-04` are resolved.

### Data and Channel Conditions

- [ ] Run holdout training experiments across all TTS generators.
- [ ] Convert `Synthetic_Turkish_TTS_Data` Parquet records to WAV or ingest them directly via a Parquet reader in the manifest pipeline.
- [ ] Verify A-law, varying Opus bitrates/packet loss, GSM-FR, and AMR-NB conditions in an environment with the corresponding encoders.
- [ ] Add an external real telephony/VoIP test set (see `SCI-04` for two-class scope).

### Model Comparison and Evaluation

- [ ] Complete clean-channel and telephony-channel baseline training with AASIST.
- [ ] Train and compare AASIST-L, RawNet2, and RawGAT-ST under identical splits and protocols.
- [ ] Complete XLS-R smoke test and full training; report pretrained-initialized and from-scratch results separately.
- [ ] Generate summary CSV/JSON artifacts and result tables broken down by model, generator, and codec.
- [ ] Record the code commit hash and dataset manifest hash in every run.

### Productization (Only if Decided)

- [ ] Build a single-file audio inference CLI via `predict.py`.
- [ ] Support WAV, MP3, and 8 kHz audio inputs.
- [ ] Return predicted label, probability score, and model identifier.
- [ ] Add a FastAPI (or equivalent) serving layer.
- [ ] Evaluate Docker containerization.
- [ ] Provide sample test clips and sample output schemas.

## 6. Release and Closure Checklist

Repository checks to run before every code, protocol, or documentation update:

```bash
python3 scripts/check_repository.py
python3 -m unittest discover -s tests
git status --short --branch
git diff --stat
```

- [ ] All unit tests pass (`python3 -m unittest discover -s tests`).
- [ ] `python3 scripts/check_repository.py` succeeds.
- [ ] Public repository contains no sensitive data, machine-specific absolute paths, `.env` files, tokens, raw audio, manifests, or checkpoints.
- [ ] New datasets and experiment outputs remain excluded via `.gitignore`.
- [ ] Changes are reviewed and integrated into `main` via standard workflow (no force-push or `--mirror`).
- [ ] Open scientific items are never checked off (`[x]`) without verified acceptance-criteria evidence; every closed item records date and evidence.

## 7. Known Blockers

| Item | Blocker |
| --- | --- |
| `SCI-01` | No paired bona fide/spoof data in local sources; `source_only=1.0`; license/permission/access for external candidates remains unverified |
| `SCI-04` | No authorized, independent, two-class real telephony/call-center test set |
| `DATA-01` | *Closed (December 31, 2026)* — CV27 discrepancy left historical; proceeding with CV28 full export (`65,270`) and v5 |
| `SCI-03` | Waiting on `SCI-01` direction and final protocol decision; pilot run is insufficient |
| `SCI-02` | Dependent on `SCI-01` + `SCI-03` + `SCI-04` outcomes |

## 8. Update Policy

- This file is the single source of truth for open work; completed items are updated both in the summary table and in their respective phase section.
- Every new experiment or report is added under a new filename without overwriting previous files; this roadmap updates the corresponding item's status and evidence.
- As long as `SCI-01` remains open, every experiment report must retain the **SHORTCUT WARNING** and metadata shortcut table.
- Any change in phase ordering must be recorded in this file with rationale and date.
