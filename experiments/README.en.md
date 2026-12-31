# Experiment outputs

> 🌐 **Language / Dil:** [Türkçe](README.md) | **English**

In a standalone repository clone, the default location for checkpoints and
metrics is `experiments/turkish/`. Run `python scripts/project_paths.py runs`
to inspect the active directory. For each run, the pipeline creates a unique
subfolder inside this directory and writes `run_summary.json` there.

`train_turkish.py` uses only training and validation splits. It writes
`best.pth` and `metrics.json` (containing validation history) into the run
directory. When invoked with a protocol arm (`train_turkish.py --arm M1|M2`),
checkpoint saving is performed at a fixed optimizer step
(`checkpoint_optimizer_steps == 1000`) rather than best dev-EER selection (see
the [roadmap](../docs/ROADMAP.en.md)). For held-out testing, after freezing the
threshold on dev, run the
[separate evaluation command](../scripts/README.en.md#aasist-l-telephone-channel-protocol).
The historical XLS-R entry point is outside this AASIST-L protocol. The
single-epoch channel preliminary study is referred to as P0; current status,
constraints, and open items are summarized in the
[roadmap](../docs/ROADMAP.en.md). M0 directly evaluates the published AASIST-L
checkpoint without fine-tuning.

`run_turkish_pipeline.py` records the executed manifest, model, and options in
`run_summary.json`.

When sharing experiment results, report the manifest path/version, config,
model weights, epochs, batch size, seed, device, and metrics together. Never
use the test set during training; report telephone-channel and unseen-generator
results separately from clean test results.

The legacy `aasist-source/main.py` belongs to the ASVspoof-compatible workflow
and may write its outputs under `aasist-source/exp_result/`. For Turkish
experiments, use `scripts/run_turkish_pipeline.py` instead.
