#!/usr/bin/env python3
"""Generate synchronized Markdown, CSV, and JSON report cards across evaluation runs."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from reproducibility import git_commit_info, portable_path, sha256_file  # noqa: E402

SOURCE_ONLY_LIMIT = 0.65
FORMAT_ONLY_LIMIT = 0.60

PRIMARY_METRICS: tuple[str, ...] = (
    "records",
    "eer",
    "roc_auc",
    "balanced_accuracy",
    "false_alarm_on_real",
    "missed_synthetic",
    "speaker_macro_false_alarm",
    "min_dcf_symmetric",
    "min_dcf_callcenter",
    "brier_score",
    "ece_10bin",
)

DELTA_METRICS: tuple[str, ...] = (
    "eer",
    "roc_auc",
    "balanced_accuracy",
    "false_alarm_on_real",
    "missed_synthetic",
    "min_dcf_callcenter",
)

CSV_COLUMNS: tuple[str, ...] = (
    "run",
    "condition",
    "records",
    "eer",
    "roc_auc",
    "balanced_accuracy",
    "false_alarm_on_real",
    "missed_synthetic",
    "speaker_macro_false_alarm",
    "min_dcf_symmetric",
    "min_dcf_callcenter",
    "brier_score",
    "ece_10bin",
    "delta_eer_vs_baseline",
    "delta_roc_auc_vs_baseline",
    "delta_balanced_accuracy_vs_baseline",
    "score_mode",
    "manifest_sha256",
    "checkpoint_sha256",
    "git_commit",
    "sci_01_status",
)


def parse_run_spec(spec: str) -> tuple[str, Path]:
    """Parse a ``LABEL=EVAL_JSON`` specification."""
    if "=" not in spec:
        raise ValueError(f"Run argument must use LABEL=EVAL_JSON format: {spec!r}")
    label, raw_path = spec.split("=", 1)
    label = label.strip()
    raw_path = raw_path.strip()
    if not label or not raw_path:
        raise ValueError(f"Run argument requires non-empty LABEL and PATH: {spec!r}")
    return label, Path(raw_path)


def _as_finite_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    if isinstance(value, dict) and "mean" in value:
        return _as_finite_float(value["mean"])
    return None


def _as_std_float(value: Any) -> float | None:
    if isinstance(value, dict) and "std" in value:
        return _as_finite_float(value["std"])
    return None


def evaluate_sci_01_gate(audit_path: Path | None) -> dict[str, Any]:
    """Evaluate the mandatory SCI-01 shortcut gate from an optional audit JSON."""
    if audit_path is None:
        banner = (
            "KISAYOL UYARISI (SCI-01: UNVERIFIED): --shortcut-audit raporu saglanmadi. "
            "Metadata ve akustik kisayol denetimi dogrulanmadan bu metrikler tek basina "
            "kisayolsuz genelleme kaniti olarak raporlanmamalidir."
        )
        return {
            "sci_01_status": "UNVERIFIED",
            "triggered": True,
            "reasons": ["shortcut_audit_omitted"],
            "banner": banner,
            "audit_path": None,
            "audit_sha256": None,
            "max_source_only": None,
            "max_format_only": None,
            "acoustic_shortcut_warning": None,
        }

    payload = json.loads(audit_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Shortcut audit file must contain a JSON object: {audit_path}")

    source_vals: list[float] = []
    format_vals: list[float] = []

    bacc = payload.get("balanced_accuracy")
    if isinstance(bacc, dict):
        top_src = _as_finite_float(bacc.get("source_only"))
        top_fmt = _as_finite_float(bacc.get("format_only"))
        if top_src is not None:
            source_vals.append(top_src)
        if top_fmt is not None:
            format_vals.append(top_fmt)
        for entry in bacc.values():
            if isinstance(entry, dict):
                src = _as_finite_float(entry.get("source_only"))
                fmt = _as_finite_float(entry.get("format_only"))
                if src is not None:
                    source_vals.append(src)
                if fmt is not None:
                    format_vals.append(fmt)

    for key, target in (("source_only", source_vals), ("format_only", format_vals)):
        direct = _as_finite_float(payload.get(key))
        if direct is not None:
            target.append(direct)

    max_source_only = max(source_vals) if source_vals else None
    max_format_only = max(format_vals) if format_vals else None
    acoustic_warning = payload.get("acoustic_shortcut_warning") is True
    explicit_shortcut_warning = payload.get("shortcut_warning") is True

    reasons: list[str] = []
    if max_source_only is not None and max_source_only > SOURCE_ONLY_LIMIT:
        reasons.append(f"source_only={max_source_only:.4f} > {SOURCE_ONLY_LIMIT:.2f}")
    if max_format_only is not None and max_format_only > FORMAT_ONLY_LIMIT:
        reasons.append(f"format_only={max_format_only:.4f} > {FORMAT_ONLY_LIMIT:.2f}")
    if acoustic_warning:
        reasons.append("acoustic_shortcut_warning=true")
    if not reasons and explicit_shortcut_warning:
        reasons.append("shortcut_warning=true")

    if reasons:
        status = "OPEN"
        banner = (
            f"KISAYOL UYARISI (SCI-01: OPEN): {', '.join(reasons)}. "
            "Veri setinde sinif-ayirici metadata veya akustik kisayol tespit edildi; "
            "asagidaki metrikler SCI-01 acik uyarisi ile birlikte yorumlanmalidir."
        )
        triggered = True
    else:
        status = "PASS"
        banner = None
        triggered = False

    return {
        "sci_01_status": status,
        "triggered": triggered,
        "reasons": reasons,
        "banner": banner,
        "audit_path": portable_path(audit_path),
        "audit_sha256": sha256_file(audit_path),
        "max_source_only": max_source_only,
        "max_format_only": max_format_only,
        "acoustic_shortcut_warning": (
            bool(payload["acoustic_shortcut_warning"])
            if "acoustic_shortcut_warning" in payload
            else None
        ),
    }


def _extract_run_conditions(payload: dict[str, Any], path: Path) -> tuple[dict[str, dict[str, Any]], bool]:
    """Extract condition metric mappings from single-seed or multi-seed JSON."""
    if isinstance(payload.get("test"), dict):
        return payload["test"], False
    if isinstance(payload.get("conditions"), dict):
        return payload["conditions"], True
    raise ValueError(f"Evaluation JSON missing 'test' or 'conditions' mapping: {path}")


def _extract_provenance(label: str, path: Path, payload: dict[str, Any], is_multiseed: bool) -> dict[str, Any]:
    meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    git_info = payload.get("git") if isinstance(payload.get("git"), dict) else {"commit": None, "dirty": None}
    score_mode = payload.get("score_mode") or meta.get("score_mode") or "softmax"
    manifest_sha256 = payload.get("manifest_sha256") or meta.get("manifest_sha256")
    checkpoint_sha256 = payload.get("checkpoint_sha256") or meta.get("checkpoint_sha256")
    config_sha256 = payload.get("config_sha256") or meta.get("config_sha256")
    return {
        "label": label,
        "input_path": portable_path(path),
        "input_sha256": sha256_file(path),
        "kind": "multiseed_aggregate" if is_multiseed else "single_eval",
        "arm": payload.get("arm") or meta.get("arm"),
        "seed": payload.get("seed"),
        "seed_count": payload.get("seed_count") if is_multiseed else 1,
        "score_mode": score_mode,
        "threshold": _as_finite_float(payload.get("threshold")),
        "git": {
            "commit": git_info.get("commit"),
            "dirty": git_info.get("dirty"),
        },
        "manifest_sha256": manifest_sha256,
        "checkpoint_sha256": checkpoint_sha256,
        "config_sha256": config_sha256,
    }


def _fmt_num(value: float | None, digits: int = 4, signed: bool = False) -> str:
    if value is None:
        return "-"
    if signed:
        return f"{value:+.{digits}f}"
    return f"{value:.{digits}f}"


def _fmt_metric_cell(value: float | None, std: float | None = None, *, is_int: bool = False) -> str:
    if value is None:
        return "-"
    if is_int:
        return str(int(round(value)))
    if std is not None:
        return f"{value:.4f} ± {std:.4f}"
    return f"{value:.4f}"


def _short_sha(value: str | None) -> str:
    if not value:
        return "-"
    return value[:12]


def build_report_card(
    run_specs: list[tuple[str, Path]],
    *,
    shortcut_audit: Path | None = None,
    baseline: str | None = None,
) -> dict[str, Any]:
    """Load evaluation JSON files and build the synchronized report-card payload."""
    if not run_specs:
        raise ValueError("Provide at least one --runs LABEL=EVAL_JSON input")

    seen_labels: set[str] = set()
    runs_data: list[dict[str, Any]] = []
    condition_order: list[str] = []

    for label, path in run_specs:
        if label in seen_labels:
            raise ValueError(f"Duplicate run label: {label!r}")
        seen_labels.add(label)
        if not path.is_file():
            raise FileNotFoundError(f"Evaluation JSON not found: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"Evaluation file must contain a JSON object: {path}")
        conditions, is_multiseed = _extract_run_conditions(payload, path)
        provenance = _extract_provenance(label, path, payload, is_multiseed)

        parsed_conditions: dict[str, dict[str, Any]] = {}
        for cond_name, metrics_dict in conditions.items():
            if not isinstance(metrics_dict, dict):
                continue
            if cond_name not in condition_order:
                condition_order.append(cond_name)
            parsed_metrics: dict[str, float | None] = {}
            parsed_stds: dict[str, float | None] = {}
            for key in PRIMARY_METRICS:
                raw_val = metrics_dict.get(key)
                parsed_metrics[key] = _as_finite_float(raw_val)
                parsed_stds[key] = _as_std_float(raw_val)
            parsed_conditions[cond_name] = {
                "metrics": parsed_metrics,
                "stds": parsed_stds,
            }

        external_real = payload.get("external_real") if isinstance(payload.get("external_real"), dict) else {}
        runs_data.append({
            "label": label,
            "provenance": provenance,
            "conditions": parsed_conditions,
            "external_real": external_real,
        })

    if baseline is not None and baseline not in seen_labels:
        raise ValueError(f"Baseline label {baseline!r} not found among runs: {', '.join(sorted(seen_labels))}")

    sci_01 = evaluate_sci_01_gate(shortcut_audit)
    sci_01_status = sci_01["sci_01_status"]

    baseline_run = next((item for item in runs_data if item["label"] == baseline), None)

    rows: list[dict[str, Any]] = []
    deltas_vs_baseline: dict[str, dict[str, dict[str, float | None]]] = {}

    for run in runs_data:
        label = run["label"]
        prov = run["provenance"]
        git_commit = prov["git"]["commit"]
        for cond_name in condition_order:
            if cond_name not in run["conditions"]:
                continue
            m = run["conditions"][cond_name]["metrics"]
            stds = run["conditions"][cond_name]["stds"]

            delta_map: dict[str, float | None] = {}
            if baseline_run is not None and label != baseline and cond_name in baseline_run["conditions"]:
                base_m = baseline_run["conditions"][cond_name]["metrics"]
                for metric_key in DELTA_METRICS:
                    cur = m.get(metric_key)
                    ref = base_m.get(metric_key)
                    delta_map[metric_key] = (cur - ref) if (cur is not None and ref is not None) else None
                deltas_vs_baseline.setdefault(label, {})[cond_name] = delta_map

            row: dict[str, Any] = {
                "run": label,
                "condition": cond_name,
                "records": int(round(m["records"])) if m["records"] is not None else None,
                "eer": m["eer"],
                "roc_auc": m["roc_auc"],
                "balanced_accuracy": m["balanced_accuracy"],
                "false_alarm_on_real": m["false_alarm_on_real"],
                "missed_synthetic": m["missed_synthetic"],
                "speaker_macro_false_alarm": m["speaker_macro_false_alarm"],
                "min_dcf_symmetric": m["min_dcf_symmetric"],
                "min_dcf_callcenter": m["min_dcf_callcenter"],
                "brier_score": m["brier_score"],
                "ece_10bin": m["ece_10bin"],
                "delta_eer_vs_baseline": delta_map.get("eer"),
                "delta_roc_auc_vs_baseline": delta_map.get("roc_auc"),
                "delta_balanced_accuracy_vs_baseline": delta_map.get("balanced_accuracy"),
                "score_mode": prov["score_mode"],
                "manifest_sha256": prov["manifest_sha256"],
                "checkpoint_sha256": prov["checkpoint_sha256"],
                "git_commit": git_commit,
                "sci_01_status": sci_01_status,
                "_stds": stds,
            }
            rows.append(row)

    json_rows = [{k: v for k, v in row.items() if k != "_stds"} for row in rows]
    return {
        "schema_version": 1,
        "generator_git": git_commit_info(),
        "sci_01_status": sci_01_status,
        "sci_01_audit": sci_01,
        "baseline": baseline,
        "runs": [
            {
                "label": run["label"],
                "provenance": run["provenance"],
                "conditions": {
                    cname: cdata["metrics"] for cname, cdata in run["conditions"].items()
                },
                "external_real": run["external_real"],
            }
            for run in runs_data
        ],
        "rows": json_rows,
        "deltas_vs_baseline": deltas_vs_baseline,
        "_render_rows": rows,
        "_runs_data": runs_data,
    }


def render_csv(report: dict[str, Any]) -> str:
    """Serialize report-card rows into synchronized CSV text."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(CSV_COLUMNS), lineterminator="\n")
    writer.writeheader()
    for row in report["rows"]:
        out = {}
        for col in CSV_COLUMNS:
            val = row.get(col)
            out[col] = "" if val is None else val
        writer.writerow(out)
    return buf.getvalue()


def render_markdown(report: dict[str, Any]) -> str:
    """Render the human-readable Markdown report card with SCI-01 gate banner."""
    lines: list[str] = []
    sci_01 = report["sci_01_audit"]
    status = report["sci_01_status"]

    if sci_01["banner"]:
        lines.append("> [!WARNING]")
        lines.append(f"> **{sci_01['banner']}**")
        lines.append("")

    lines.append("# Evaluation Report Card")
    lines.append("")
    lines.append(f"- **SCI-01 Gate Status:** `{status}`")
    if sci_01["audit_path"]:
        lines.append(
            f"- **Shortcut Audit:** `{sci_01['audit_path']}` "
            f"(sha256=`{_short_sha(sci_01['audit_sha256'])}`, "
            f"max `source_only`={_fmt_num(sci_01['max_source_only'])}, "
            f"max `format_only`={_fmt_num(sci_01['max_format_only'])}, "
            f"`acoustic_shortcut_warning`={sci_01['acoustic_shortcut_warning']})"
        )
    else:
        lines.append("- **Shortcut Audit:** _not provided (`--shortcut-audit` omitted)_")
    if report["baseline"]:
        lines.append(f"- **Baseline Run:** `{report['baseline']}`")
    lines.append("")

    lines.append("## Condition Metrics")
    lines.append("")
    has_baseline = report["baseline"] is not None
    headers = [
        "Run",
        "Condition",
        "N",
        "EER",
        "ROC-AUC",
        "BalAcc",
        "FA(Real)",
        "Miss(Spoof)",
        "minDCF(CC)",
        "Brier",
        "ECE-10",
    ]
    if has_baseline:
        headers.extend(["ΔEER", "ΔAUC", "ΔBalAcc"])

    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in report["_render_rows"]:
        stds = row.get("_stds") or {}
        cells = [
            f"`{row['run']}`",
            f"`{row['condition']}`",
            _fmt_metric_cell(row["records"], is_int=True),
            _fmt_metric_cell(row["eer"], stds.get("eer")),
            _fmt_metric_cell(row["roc_auc"], stds.get("roc_auc")),
            _fmt_metric_cell(row["balanced_accuracy"], stds.get("balanced_accuracy")),
            _fmt_metric_cell(row["false_alarm_on_real"], stds.get("false_alarm_on_real")),
            _fmt_metric_cell(row["missed_synthetic"], stds.get("missed_synthetic")),
            _fmt_metric_cell(row["min_dcf_callcenter"], stds.get("min_dcf_callcenter")),
            _fmt_metric_cell(row["brier_score"], stds.get("brier_score")),
            _fmt_metric_cell(row["ece_10bin"], stds.get("ece_10bin")),
        ]
        if has_baseline:
            cells.extend([
                _fmt_num(row["delta_eer_vs_baseline"], signed=True),
                _fmt_num(row["delta_roc_auc_vs_baseline"], signed=True),
                _fmt_num(row["delta_balanced_accuracy_vs_baseline"], signed=True),
            ])
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    ext_rows: list[tuple[str, str, dict[str, Any]]] = []
    for run in report["_runs_data"]:
        for ext_name, ext_metrics in sorted(run["external_real"].items()):
            if isinstance(ext_metrics, dict):
                ext_rows.append((run["label"], ext_name, ext_metrics))
    if ext_rows:
        lines.append("## External Real Controls")
        lines.append("")
        lines.append("| Run | Control | Records | FA(Real) | Speaker Macro FA | Manifest SHA-256 |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for label, ext_name, ext_m in ext_rows:
            lines.append(
                f"| `{label}` | `{ext_name}` | "
                f"{_fmt_metric_cell(_as_finite_float(ext_m.get('records')), is_int=True)} | "
                f"{_fmt_num(_as_finite_float(ext_m.get('false_alarm_on_real')))} | "
                f"{_fmt_num(_as_finite_float(ext_m.get('speaker_macro_false_alarm')))} | "
                f"`{_short_sha(ext_m.get('manifest_sha256'))}` |"
            )
        lines.append("")

    lines.append("## Provenance")
    lines.append("")
    lines.append("| Run | Score Mode | Git Commit | Dirty | Manifest SHA-256 | Checkpoint SHA-256 | Input SHA-256 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for run in report["runs"]:
        prov = run["provenance"]
        git_info = prov["git"]
        lines.append(
            f"| `{run['label']}` | `{prov['score_mode']}` | "
            f"`{_short_sha(git_info.get('commit'))}` | `{git_info.get('dirty')}` | "
            f"`{_short_sha(prov.get('manifest_sha256'))}` | "
            f"`{_short_sha(prov.get('checkpoint_sha256'))}` | "
            f"`{_short_sha(prov.get('input_sha256'))}` |"
        )
    lines.append("")
    return "\n".join(lines)


def write_report_card(report: dict[str, Any], output_dir: Path) -> dict[str, Path]:
    """Write ``report_card.md``, ``report_card.csv``, and ``report_card.json`` without overwriting."""
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists (refusing overwrite): {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)

    md_path = output_dir / "report_card.md"
    csv_path = output_dir / "report_card.csv"
    json_path = output_dir / "report_card.json"

    json_payload = {k: v for k, v in report.items() if not k.startswith("_")}

    with md_path.open("x", encoding="utf-8") as handle:
        handle.write(render_markdown(report))
    with csv_path.open("x", encoding="utf-8") as handle:
        handle.write(render_csv(report))
    with json_path.open("x", encoding="utf-8") as handle:
        json.dump(json_payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    return {"md": md_path, "csv": csv_path, "json": json_path}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        action="extend",
        nargs="+",
        required=True,
        metavar="LABEL=EVAL_JSON",
        help="Repeatable LABEL=EVAL_JSON run specification.",
    )
    parser.add_argument(
        "--shortcut-audit",
        type=Path,
        default=None,
        help="Optional protocol shortcut audit JSON for the mandatory SCI-01 gate.",
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default=None,
        help="Optional run LABEL used to compute metric deltas.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New output directory for report_card.{md,csv,json} (refuses overwrite).",
    )
    args = parser.parse_args(argv)

    if args.output_dir.exists():
        parser.error("Use a new --output-dir path (never overwrite an existing report card)")

    try:
        run_specs = [parse_run_spec(spec) for spec in args.runs]
        report = build_report_card(
            run_specs,
            shortcut_audit=args.shortcut_audit,
            baseline=args.baseline,
        )
        paths = write_report_card(report, args.output_dir)
    except (ValueError, FileNotFoundError, FileExistsError, json.JSONDecodeError) as error:
        parser.error(str(error))

    print(
        f"Wrote report card ({report['sci_01_status']}): "
        f"{paths['md'].name}, {paths['csv'].name}, {paths['json'].name}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
