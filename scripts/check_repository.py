"""Run dependency-free consistency checks for the repository."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from project_paths import PATHS


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FILES = (
    "README.md",
    "CONTRIBUTING.md",
    "project-layout.json",
    "setup-linux.sh",
    "setup-macos.sh",
    "setup-windows.ps1",
    "scripts/install-macos.sh",
    "scripts/install-windows.ps1",
    "scripts/run_turkish_pipeline.py",
    "scripts/train_turkish.py",
    "scripts/validate_manifest.py",
    "scripts/verify_models.py",
)
REQUIRED_DIRECTORIES = (
    "aasist-source/config",
    "aasist-source/models",
    "dataset",
    "docs",
    "experiments",
    "scripts",
)
OPTIONAL_MANIFESTS = (
    "commonvoice_tr_manifest.jsonl",
    "turkish_manifest.jsonl",
    "turkish_speaker_disjoint_manifest_commonvoice27.jsonl",
)


def fail(message: str) -> None:
    raise SystemExit(f"[HATA] {message}")


def check_paths() -> None:
    for relative in REQUIRED_FILES:
        if not (ROOT / relative).is_file():
            fail(f"Gerekli dosya eksik: {relative}")
    for relative in REQUIRED_DIRECTORIES:
        if not (ROOT / relative).is_dir():
            fail(f"Gerekli klasör eksik: {relative}")


def check_tracked_files() -> None:
    if not (ROOT / ".git").exists():
        return
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--ignored", "--exclude-from=.gitignore", "-z"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    )
    if result.stdout:
        paths = result.stdout.decode("utf-8", errors="replace").rstrip("\0").split("\0")
        fail("Yayımlama dışı Git dosyaları: " + ", ".join(sorted(paths)))


def check_manifests() -> None:
    for relative in OPTIONAL_MANIFESTS:
        path = PATHS["manifests"] / relative
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as error:
                    fail(f"{relative}:{line_number} geçersiz JSON: {error.msg}")
                if not isinstance(value, dict):
                    fail(f"{relative}:{line_number} JSON nesnesi olmalı")


def check_python_compile() -> None:
    result = subprocess.run(
        [
            sys.executable, "-m", "compileall", "-q", "-x", r"(^|[/\\])\._",
            "aasist-source", "scripts", "tests",
        ],
        cwd=ROOT,
        check=False,
    )
    if result.returncode:
        fail("Python sözdizimi kontrolü başarısız")


def main() -> int:
    check_paths()
    check_tracked_files()
    check_manifests()
    check_python_compile()
    print("Repo kontrolü başarılı.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
