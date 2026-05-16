from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from _bootstrap import bootstrap

PROJECT_ROOT = bootstrap()

from utils.io import ensure_dir, read_json, write_csv  # noqa: E402


SUMMARY_KEYS = [
    "experiment_name",
    "dataset_name",
    "phase_progress",
    "run_interrupted",
    "final_phase",
    "final_epoch",
    "final_train_loss",
    "final_train_l1",
    "final_train_ssim_loss",
    "final_train_gradient_loss",
    "best_history_psnr",
    "best_history_ssim",
    "best_history_pff",
    "validation_num_samples",
    "validation_psnr",
    "validation_ssim",
    "validation_pff",
    "validation_edge_fidelity",
    "validation_texture_fidelity",
    "validation_contrast_fidelity",
]


def read_summary(path: Path) -> dict[str, Any]:
    if path.suffix.lower() == ".json":
        data = read_json(path)
        return dict(data.get("summary", data))
    if path.suffix.lower() == ".csv":
        with open(path, "r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            return {}
        return dict(rows[0])
    raise ValueError(f"Unsupported summary file: {path}")


def find_summaries(experiments_dir: Path) -> list[Path]:
    by_experiment_dir: dict[Path, Path] = {}
    for path in sorted(experiments_dir.rglob("*.json")):
        if path.name in {"manifest.json"}:
            continue
        if path.name.endswith("_summary.json") or path.name == "summary.json":
            by_experiment_dir[path.parent] = path
    for path in sorted(experiments_dir.rglob("*.csv")):
        if path.name.endswith("_epochs.csv") or path.name.endswith("_samples.csv"):
            continue
        if path.name.endswith("_summary.csv") or path.name == "summary.csv":
            by_experiment_dir.setdefault(path.parent, path)
    return sorted(by_experiment_dir.values())


def format_value(value: Any) -> str:
    if value is None:
        return "-"
    return str(value)


def write_markdown(rows: list[dict[str, Any]], output_path: Path) -> None:
    ensure_dir(output_path.parent)
    lines = ["# Experiment Comparison", ""]
    lines.append("| " + " | ".join(SUMMARY_KEYS) + " |")
    lines.append("| " + " | ".join(["---"] * len(SUMMARY_KEYS)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(format_value(row.get(key)) for key in SUMMARY_KEYS) + " |")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="*", default=None, help="Summary JSON/CSV files")
    parser.add_argument(
        "--experiments-dir",
        default=str(PROJECT_ROOT.parent / "artifacts" / "experiments"),
        help="Directory to scan when --inputs is omitted",
    )
    parser.add_argument(
        "--output-prefix",
        default=str(PROJECT_ROOT.parent / "artifacts" / "reports" / "experiment_comparison"),
    )
    args = parser.parse_args()

    input_paths = [Path(path) for path in args.inputs] if args.inputs else find_summaries(Path(args.experiments_dir))
    rows = [read_summary(path) for path in input_paths if path.exists()]
    rows = [row for row in rows if row]
    rows.sort(key=lambda row: str(row.get("experiment_name", "")))

    output_prefix = Path(args.output_prefix)
    csv_path = output_prefix.with_suffix(".csv")
    md_path = output_prefix.with_suffix(".md")
    write_csv(rows, csv_path)
    write_markdown(rows, md_path)
    print(f"[compare] experiments={len(rows)}")
    print(f"[compare] csv={csv_path}")
    print(f"[compare] markdown={md_path}")


if __name__ == "__main__":
    main()
