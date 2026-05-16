from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

from _bootstrap import bootstrap

PROJECT_ROOT = bootstrap()

from utils.io import ensure_dir, write_json  # noqa: E402


def copy_if_exists(source: Path, destination: Path) -> dict:
    if not source.exists():
        return {
            "source": str(source),
            "destination": str(destination),
            "copied": False,
            "reason": "missing",
        }
    ensure_dir(destination.parent)
    shutil.copy2(source, destination)
    stat = destination.stat()
    return {
        "source": str(source),
        "destination": str(destination),
        "copied": True,
        "bytes": stat.st_size,
        "modified_time": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
    }


def resolve_checkpoint_files(checkpoint_dir: Path, requested: list[str]) -> list[Path]:
    if requested == ["all"]:
        return sorted(checkpoint_dir.glob("*.pt"))
    return [checkpoint_dir / name for name in requested]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="Experiment name, for example baseline_current")
    parser.add_argument(
        "--output-root",
        default=str(PROJECT_ROOT.parent / "artifacts" / "experiments"),
        help="Directory that will contain archived experiments",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=str(PROJECT_ROOT / "artifacts" / "checkpoints"),
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=["best.pt", "last.pt", "interrupted.pt"],
        help="Checkpoint filenames to copy, or 'all'",
    )
    parser.add_argument(
        "--history",
        default=str(PROJECT_ROOT.parent / "artifacts" / "reports" / "curriculum_history.json"),
    )
    parser.add_argument("--validation", default=None, help="Optional validation_metrics JSON to copy")
    parser.add_argument("--model-config", default=None)
    parser.add_argument("--curriculum-config", default=None)
    parser.add_argument("--notes", default="")
    args = parser.parse_args()

    experiment_dir = Path(args.output_root) / args.name
    checkpoint_out_dir = experiment_dir / "checkpoints"
    report_out_dir = experiment_dir / "reports"
    config_out_dir = experiment_dir / "configs"
    ensure_dir(experiment_dir)

    checkpoint_dir = Path(args.checkpoint_dir)
    copied_checkpoints = [
        copy_if_exists(path, checkpoint_out_dir / path.name)
        for path in resolve_checkpoint_files(checkpoint_dir, list(args.checkpoints))
    ]

    copied_reports = []
    if args.history:
        history_path = Path(args.history)
        copied_reports.append(copy_if_exists(history_path, report_out_dir / history_path.name))
    if args.validation:
        validation_path = Path(args.validation)
        copied_reports.append(copy_if_exists(validation_path, report_out_dir / validation_path.name))

    copied_configs = []
    for config_arg in [args.model_config, args.curriculum_config]:
        if not config_arg:
            continue
        config_path = Path(config_arg)
        copied_configs.append(copy_if_exists(config_path, config_out_dir / config_path.name))

    manifest = {
        "name": args.name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "experiment_dir": str(experiment_dir),
        "notes": args.notes,
        "checkpoints": copied_checkpoints,
        "reports": copied_reports,
        "configs": copied_configs,
    }
    manifest_path = experiment_dir / "manifest.json"
    write_json(manifest, manifest_path)

    print(f"[archive] experiment_dir={experiment_dir}")
    print(f"[archive] manifest={manifest_path}")
    copied_count = sum(1 for item in copied_checkpoints + copied_reports + copied_configs if item["copied"])
    missing_count = sum(1 for item in copied_checkpoints + copied_reports + copied_configs if not item["copied"])
    print(f"[archive] copied={copied_count} missing={missing_count}")


if __name__ == "__main__":
    main()
