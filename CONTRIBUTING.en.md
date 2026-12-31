# Contributing Guide

> 🌐 **Language / Dil:** [Türkçe](CONTRIBUTING.md) | **English**

## Before You Start

1. Keep changes small and focused on a single purpose.
2. Datasets, manifests, model weights, application documents, virtual
   environments, and experiment outputs remain in the local workspace. Do not
   commit them. Never add personal information, access keys, or application
   documents. Use relative paths and anonymized or synthetic test inputs in
   examples.
3. Preserve the license and attribution requirements of all datasets.
4. Update the root `README.md` / `README.en.md` and relevant subdirectory
   README files together whenever usage or CLI commands change.

## File Naming

Use `snake_case.py` for Python modules and CLI scripts, and `kebab-case.sh` /
`kebab-case.ps1` for shell and PowerShell scripts. Keep standard documentation
filenames (`README.md`, `CONTRIBUTING.md`, and their `.en.md` counterparts).
Name dated development logs using `YYYY-MM-DD-short-topic.md`. Preserve
third-party source names and file identifiers defined by experimental
protocols. When renaming any file, update all calling scripts and documentation
links together.

## Checks

```bash
make check
make compile
make test
```

`make check` runs dependency-free repository structure checks, manifest JSONL
validation, and Python syntax checks together. `make compile` reruns only the
Python bytecode compilation check; if `make` is not installed, you can run the
same commands directly with `python3`. Make targets resolve the interpreter via
the `PYTHON` variable (defaulting to `python3`); on machines with multiple
Python installations, pass the interpreter explicitly:

```bash
make PYTHON=/absolute/path/to/venv/bin/python check compile test
```

Model training and evaluation may require datasets and a GPU. Include the exact
commands executed and the configuration used in your pull request description.
For documentation changes, also specify which workflow and platform were
verified.

## Pull Requests

Your pull request description should include the goal, modified files,
verification commands, and any relevant metric results. Rather than uploading
large binary files directly to GitHub, link to a version-controlled model/data
repository or an external artifact store.
