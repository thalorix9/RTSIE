from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from _bootstrap import bootstrap

PROJECT_ROOT = bootstrap()

from utils.io import ensure_dir, read_json, write_csv, write_json  # noqa: E402


def flatten_epoch_rows(history_data: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not history_data:
        return []
    rows: list[dict[str, Any]] = []
    for phase_index, phase in enumerate(history_data.get("phases", []), start=1):
        phase_base = {
            "phase_index": phase_index,
            "phase": phase.get("phase"),
            "dataset_scope": phase.get("dataset_scope"),
            "patch_size": phase.get("patch_size"),
            "val_patch_size": phase.get("val_patch_size"),
            "batch_size": phase.get("batch_size"),
            "num_workers": phase.get("num_workers"),
            "sampler_mode": phase.get("sampler_mode"),
            "sampler_strength": phase.get("sampler_strength"),
            "planned_epochs": phase.get("epochs"),
            "completed_epochs": phase.get("completed_epochs"),
            "phase_interrupted": phase.get("interrupted"),
            "train_image_count": phase.get("train_image_count"),
            "val_image_count": phase.get("val_image_count"),
        }
        for epoch_row in phase.get("history", []):
            row = dict(phase_base)
            row.update(epoch_row)
            rows.append(row)
    return rows


def build_phase_progress(history_data: dict[str, Any] | None) -> tuple[list[dict[str, Any]], str]:
    if not history_data:
        return [], ""
    rows: list[dict[str, Any]] = []
    parts: list[str] = []
    for phase in history_data.get("phases", []):
        row = {
            "phase": phase.get("phase"),
            "dataset_scope": phase.get("dataset_scope"),
            "patch_size": phase.get("patch_size"),
            "batch_size": phase.get("batch_size"),
            "sampler_mode": phase.get("sampler_mode"),
            "sampler_strength": phase.get("sampler_strength"),
            "completed_epochs": phase.get("completed_epochs"),
            "planned_epochs": phase.get("epochs"),
            "interrupted": phase.get("interrupted"),
        }
        rows.append(row)
        parts.append(
            f"{row['phase']}:{row['completed_epochs']}/{row['planned_epochs']}"
            + ("(interrupted)" if row["interrupted"] else "")
        )
    return rows, "; ".join(parts)


def select_final_epoch_row(epoch_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not epoch_rows:
        return None
    return epoch_rows[-1]


def select_best_metric_row(epoch_rows: list[dict[str, Any]], metric_name: str) -> dict[str, Any] | None:
    candidates = [row for row in epoch_rows if row.get(metric_name) is not None]
    if not candidates:
        return None
    return max(candidates, key=lambda row: float(row[metric_name]))


def build_summary_row(
    history_data: dict[str, Any] | None,
    validation_data: dict[str, Any] | None,
    history_path: Path | None,
    validation_path: Path | None,
    experiment_name: str,
) -> dict[str, Any]:
    epoch_rows = flatten_epoch_rows(history_data)
    phase_rows, phase_progress = build_phase_progress(history_data)
    final_row = select_final_epoch_row(epoch_rows)
    best_psnr_row = select_best_metric_row(epoch_rows, "psnr")
    best_ssim_row = select_best_metric_row(epoch_rows, "ssim")
    best_pff_row = select_best_metric_row(epoch_rows, "pathology_feature_fidelity")

    runtime = history_data.get("runtime", {}) if history_data else {}
    summary: dict[str, Any] = {
        "experiment_name": experiment_name,
        "history_path": str(history_path) if history_path else None,
        "validation_path": str(validation_path) if validation_path else None,
        "dataset_name": history_data.get("dataset_name") if history_data else None,
        "device": runtime.get("device"),
        "skip_val": runtime.get("skip_val"),
        "val_interval": runtime.get("val_interval"),
        "phase_count": len(history_data.get("phases", [])) if history_data else 0,
        "phase_progress": phase_progress,
        "run_interrupted": any(bool(row.get("interrupted")) for row in phase_rows),
    }

    if final_row is not None:
        summary.update(
            {
                "final_phase": final_row.get("phase"),
                "final_epoch": final_row.get("epoch"),
                "final_train_loss": final_row.get("train_loss"),
                "final_train_l1": final_row.get("train_l1"),
                "final_train_ssim_loss": final_row.get("train_ssim_loss"),
                "final_train_gradient_loss": final_row.get("train_gradient_loss"),
                "final_history_psnr": final_row.get("psnr"),
                "final_history_ssim": final_row.get("ssim"),
                "final_history_pff": final_row.get("pathology_feature_fidelity"),
                "final_history_edge_fidelity": final_row.get("edge_fidelity"),
                "final_history_texture_fidelity": final_row.get("texture_fidelity"),
                "final_history_contrast_fidelity": final_row.get("contrast_fidelity"),
            }
        )

    if best_psnr_row is not None:
        summary.update(
            {
                "best_history_psnr": best_psnr_row.get("psnr"),
                "best_history_psnr_phase": best_psnr_row.get("phase"),
                "best_history_psnr_epoch": best_psnr_row.get("epoch"),
            }
        )
    if best_ssim_row is not None:
        summary.update(
            {
                "best_history_ssim": best_ssim_row.get("ssim"),
                "best_history_ssim_phase": best_ssim_row.get("phase"),
                "best_history_ssim_epoch": best_ssim_row.get("epoch"),
            }
        )
    if best_pff_row is not None:
        summary.update(
            {
                "best_history_pff": best_pff_row.get("pathology_feature_fidelity"),
                "best_history_pff_phase": best_pff_row.get("phase"),
                "best_history_pff_epoch": best_pff_row.get("epoch"),
            }
        )

    if validation_data:
        summary.update(
            {
                "validation_num_samples": validation_data.get("num_samples"),
                "validation_psnr": validation_data.get("psnr"),
                "validation_ssim": validation_data.get("ssim"),
                "validation_pff": validation_data.get("pathology_feature_fidelity"),
                "validation_edge_fidelity": validation_data.get("edge_fidelity"),
                "validation_texture_fidelity": validation_data.get("texture_fidelity"),
                "validation_contrast_fidelity": validation_data.get("contrast_fidelity"),
            }
        )

    return summary


def format_value(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def build_markdown(
    summary_row: dict[str, Any],
    phase_rows: list[dict[str, Any]],
    epoch_rows: list[dict[str, Any]],
    validation_data: dict[str, Any] | None,
) -> str:
    lines: list[str] = []
    lines.append(f"# Experiment Summary: {summary_row['experiment_name']}")
    lines.append("")
    lines.append("## Overview")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| --- | --- |")
    overview_keys = [
        "dataset_name",
        "device",
        "phase_progress",
        "run_interrupted",
        "final_phase",
        "final_epoch",
        "final_train_loss",
        "final_train_l1",
        "best_history_psnr",
        "best_history_ssim",
        "best_history_pff",
        "validation_psnr",
        "validation_ssim",
        "validation_pff",
        "validation_edge_fidelity",
        "validation_texture_fidelity",
        "validation_contrast_fidelity",
    ]
    for key in overview_keys:
        if key not in summary_row:
            continue
        lines.append(f"| {key} | {format_value(summary_row.get(key))} |")

    if phase_rows:
        lines.append("")
        lines.append("## Phase Progress")
        lines.append("")
        lines.append("| Phase | Scope | Patch | Batch | Sampler | Strength | Completed | Interrupted |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for row in phase_rows:
            lines.append(
                "| "
                + " | ".join(
                    [
                        format_value(row.get("phase")),
                        format_value(row.get("dataset_scope")),
                        format_value(row.get("patch_size")),
                        format_value(row.get("batch_size")),
                        format_value(row.get("sampler_mode")),
                        format_value(row.get("sampler_strength")),
                        f"{format_value(row.get('completed_epochs'))}/{format_value(row.get('planned_epochs'))}",
                        format_value(row.get("interrupted")),
                    ]
                )
                + " |"
            )

    if epoch_rows:
        lines.append("")
        lines.append("## Best Training-History Metrics")
        lines.append("")
        lines.append("| Metric | Phase | Epoch | Value |")
        lines.append("| --- | --- | --- | --- |")
        best_specs = [
            ("psnr", "best_history_psnr_phase", "best_history_psnr_epoch", "best_history_psnr"),
            ("ssim", "best_history_ssim_phase", "best_history_ssim_epoch", "best_history_ssim"),
            ("pathology_feature_fidelity", "best_history_pff_phase", "best_history_pff_epoch", "best_history_pff"),
        ]
        for metric_name, phase_key, epoch_key, value_key in best_specs:
            if value_key not in summary_row:
                continue
            lines.append(
                f"| {metric_name} | {format_value(summary_row.get(phase_key))} | "
                f"{format_value(summary_row.get(epoch_key))} | {format_value(summary_row.get(value_key))} |"
            )

    if validation_data:
        lines.append("")
        lines.append("## Offline Validation")
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("| --- | --- |")
        for key in [
            "num_samples",
            "psnr",
            "ssim",
            "pathology_feature_fidelity",
            "edge_fidelity",
            "texture_fidelity",
            "contrast_fidelity",
        ]:
            lines.append(f"| {key} | {format_value(validation_data.get(key))} |")

    return "\n".join(lines) + "\n"


def resolve_output_prefix(
    output_prefix: str | None,
    history_path: Path | None,
    validation_path: Path | None,
) -> Path:
    if output_prefix:
        path = Path(output_prefix)
        return path.with_suffix("") if path.suffix else path
    source = validation_path or history_path
    if source is None:
        raise ValueError("At least one of --history or --validation must be provided.")
    return source.with_suffix("").with_name(source.with_suffix("").name + "_summary")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", default=None, help="Path to curriculum_history.json or train_history.json")
    parser.add_argument("--validation", default=None, help="Path to validation_metrics.json")
    parser.add_argument("--experiment-name", default=None, help="Optional experiment display name")
    parser.add_argument("--output-prefix", default=None, help="Output prefix without extension")
    args = parser.parse_args()

    history_path = Path(args.history) if args.history else None
    validation_path = Path(args.validation) if args.validation else None
    history_data = read_json(history_path) if history_path and history_path.exists() else None
    validation_data = read_json(validation_path) if validation_path and validation_path.exists() else None

    if history_data is None and validation_data is None:
        raise FileNotFoundError("No readable history or validation file was provided.")

    output_prefix = resolve_output_prefix(args.output_prefix, history_path, validation_path)
    experiment_name = (
        args.experiment_name
        or output_prefix.name
        or (history_path.stem if history_path else validation_path.stem)
    )

    summary_row = build_summary_row(
        history_data=history_data,
        validation_data=validation_data,
        history_path=history_path,
        validation_path=validation_path,
        experiment_name=experiment_name,
    )
    epoch_rows = flatten_epoch_rows(history_data)
    phase_rows, _ = build_phase_progress(history_data)
    sample_rows = list(validation_data.get("samples", [])) if validation_data else []

    summary_json_path = output_prefix.with_suffix(".json")
    summary_csv_path = output_prefix.with_suffix(".csv")
    epochs_csv_path = output_prefix.parent / f"{output_prefix.name}_epochs.csv"
    samples_csv_path = output_prefix.parent / f"{output_prefix.name}_samples.csv"
    markdown_path = output_prefix.with_suffix(".md")

    write_json(
        {
            "summary": summary_row,
            "phases": phase_rows,
            "epoch_rows": epoch_rows,
            "validation": validation_data,
        },
        summary_json_path,
    )
    write_csv([summary_row], summary_csv_path)
    write_csv(epoch_rows, epochs_csv_path)
    if sample_rows:
        write_csv(sample_rows, samples_csv_path)
    markdown = build_markdown(summary_row, phase_rows, epoch_rows, validation_data)
    ensure_dir(markdown_path.parent)
    markdown_path.write_text(markdown, encoding="utf-8")

    print(f"[summary] json={summary_json_path}")
    print(f"[summary] csv={summary_csv_path}")
    print(f"[summary] epochs_csv={epochs_csv_path}")
    if sample_rows:
        print(f"[summary] samples_csv={samples_csv_path}")
    print(f"[summary] markdown={markdown_path}")


if __name__ == "__main__":
    main()
