"""Helpers for reproducible run metadata and deterministic score archives."""

from __future__ import annotations

import gzip
import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
import sys
from pathlib import Path, PureWindowsPath
from typing import Iterable

from project_paths import BASE, ROOT, SEPARATED

DEFAULT_PACKAGES = (
    "torch",
    "torchaudio",
    "numpy",
    "scipy",
    "soundfile",
    "scikit-learn",
    "librosa",
)


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def portable_path(path: Path, base_dirs: Iterable[Path] | None = None) -> str:
    """Return a POSIX relative path without leaking machine-specific roots.

    Checks each candidate base directory in order (defaulting to the repo root
    and its parent workspace root when present). Falls back to ``path.name`` if
    the file lives outside every known root so absolute paths are never stored
    in run metadata.
    """
    resolved = path.expanduser().resolve()
    candidates = (
        list(base_dirs)
        if base_dirs is not None
        else ([ROOT, BASE] if SEPARATED else [ROOT])
    )
    for base in candidates:
        try:
            return resolved.relative_to(base.resolve()).as_posix()
        except ValueError:
            continue
    return resolved.name


def write_gzip_deterministic(path: Path, payload: bytes) -> str:
    """Write ``payload`` as gzip with ``mtime=0`` and empty header filename.

    Returns the SHA-256 digest of the resulting ``.gz`` file so repeated runs
    with identical uncompressed content always produce identical archive hashes.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            gz.write(payload)
    return sha256_file(path)


def git_commit_info(repo_root: Path = ROOT) -> dict[str, object]:
    """Return the current Git commit SHA and dirty flag, or None if unavailable."""
    try:
        commit = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        return {"commit": commit or None, "dirty": bool(status)}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def package_versions(names: Iterable[str] = DEFAULT_PACKAGES) -> dict[str, str]:
    """Return installed versions for the requested packages."""
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[/\\]")


def _is_abs_path(value: str) -> bool:
    return value.startswith(("/", "\\")) or bool(_WINDOWS_DRIVE_RE.match(value))


def _sanitize_path_arg(value: str) -> str:
    if _WINDOWS_DRIVE_RE.match(value) or value.startswith("\\\\"):
        if os.name == "nt":
            return portable_path(Path(value))
        return PureWindowsPath(value).name or "."
    if value.startswith("\\"):
        if os.name == "nt":
            return portable_path(Path(value))
        return PureWindowsPath(value).name or "."
    return portable_path(Path(value))


def sanitize_command(command: Iterable[str]) -> list[str]:
    """Strip absolute POSIX/Windows paths (including ``--flag=/path``) from CLI args."""
    sanitized: list[str] = []
    for part in command:
        if part.startswith("-") and "=" in part:
            flag, value = part.split("=", 1)
            if _is_abs_path(value):
                sanitized.append(f"{flag}={_sanitize_path_arg(value)}")
            else:
                sanitized.append(part)
        elif _is_abs_path(part):
            sanitized.append(_sanitize_path_arg(part))
        else:
            sanitized.append(part)
    return sanitized


def build_run_summary(
    *,
    config_path: Path,
    manifest_path: Path,
    checkpoint_path: Path | None,
    command: list[str],
    device: str,
    seed: int,
    arm: str | None = None,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    """Build a portable ``run_summary.json`` payload without absolute paths."""
    inputs: dict[str, dict[str, str]] = {
        "config": {"path": portable_path(config_path), "sha256": sha256_file(config_path)},
        "manifest": {"path": portable_path(manifest_path), "sha256": sha256_file(manifest_path)},
    }
    artifacts: dict[str, dict[str, str]] = {}
    if checkpoint_path is not None and checkpoint_path.exists():
        artifacts["checkpoint"] = {
            "path": checkpoint_path.name,
            "sha256": sha256_file(checkpoint_path),
        }
    safe_command = sanitize_command(command)
    summary: dict[str, object] = {
        "schema_version": 1,
        "git": git_commit_info(),
        "command": safe_command,
        "seed": seed,
        "arm": arm,
        "device": device,
        "python": sys.version.split()[0],
        "packages": package_versions(),
        "inputs": inputs,
        "artifacts": artifacts,
    }
    if extra:
        summary.update(extra)
    return summary


def write_run_summary(output_dir: Path, summary: dict[str, object]) -> Path:
    """Write ``run_summary.json`` into ``output_dir`` and return its path."""
    target = output_dir / "run_summary.json"
    target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return target
