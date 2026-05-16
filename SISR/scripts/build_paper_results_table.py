from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from _bootstrap import bootstrap

PROJECT_ROOT = bootstrap()

from utils.io import ensure_dir, read_json  # noqa: E402


METRIC_KEYS = [
    ("num_samples", "Samples"),
    ("psnr", "PSNR↑"),
    ("ssim", "SSIM↑"),
    ("pathology_feature_fidelity", "PFF↑"),
    ("edge_fidelity", "Edge↑"),
    ("texture_fidelity", "Texture↑"),
    ("contrast_fidelity", "Contrast↑"),
]


def _format_value(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _parse_entry(entry: list[str]) -> dict[str, str]:
    if len(entry) != 3:
        raise ValueError("--entry expects three values: METHOD TYPE METRICS_JSON")
    return {"method": entry[0], "type": entry[1], "path": entry[2]}


def _load_row(entry: dict[str, str]) -> dict[str, Any]:
    metrics = read_json(entry["path"])
    row: dict[str, Any] = {
        "Method": entry["method"],
        "Type": entry["type"],
        "Metrics": entry["path"],
    }
    for key, label in METRIC_KEYS:
        row[label] = metrics.get(key)
    return row


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    ensure_dir(path.parent)
    fieldnames = ["Method", "Type", *[label for _, label in METRIC_KEYS], "Metrics"]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(rows: list[dict[str, Any]], path: Path) -> None:
    ensure_dir(path.parent)
    headers = ["Method", "Type", *[label for _, label in METRIC_KEYS]]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(_format_value(row.get(header)) for header in headers) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--entry",
        action="append",
        nargs=3,
        metavar=("METHOD", "TYPE", "METRICS_JSON"),
        required=True,
        help="One table row, for example: --entry Ours Proposed artifacts/reports/quality_15ms_test_metrics.json",
    )
    parser.add_argument(
        "--output-prefix",
        default=str(PROJECT_ROOT.parent / "artifacts" / "reports" / "paper_results"),
    )
    args = parser.parse_args()

    rows = [_load_row(_parse_entry(entry)) for entry in args.entry]
    output_prefix = Path(args.output_prefix)
    _write_csv(rows, output_prefix.with_suffix(".csv"))
    _write_markdown(rows, output_prefix.with_suffix(".md"))
    print(f"[paper-table] rows={len(rows)}")
    print(f"[paper-table] csv={output_prefix.with_suffix('.csv')}")
    print(f"[paper-table] markdown={output_prefix.with_suffix('.md')}")


if __name__ == "__main__":
    main()
