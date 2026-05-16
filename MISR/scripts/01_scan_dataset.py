from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

CURRENT_DIR = Path(__file__).resolve().parent
MISR_ROOT = CURRENT_DIR.parent
PROJECT_ROOT = MISR_ROOT.parent
sys.path.append(str(MISR_ROOT / "src"))

from utils.dataset_parser import (
    SampleRecord,
    load_manifest_csv,
    merge_records_with_existing,
    save_manifest_csv,
    save_manifest_json,
    scan_dataset_root,
    summarize_records,
)
from utils.path_manager import get_dataset_root, get_reports_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Scan Dataset and build or update the MISR manifest.",
    )
    parser.add_argument("--dataset_name", type=str, default=None, help="Only scan a specific dataset.")
    parser.add_argument("--subset_name", type=str, default=None, help="Only scan a specific subset.")
    parser.add_argument("--region_id", type=str, default=None, help="Only scan a specific region.")
    parser.add_argument(
        "--manifest_csv",
        type=str,
        default=None,
        help="Optional custom CSV manifest output path.",
    )
    parser.add_argument("--save_json", action="store_true", help="Also save a JSON manifest.")
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="Update the existing manifest while preserving downstream status columns.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Ignore any existing manifest and rebuild the current scan scope from scratch.",
    )
    parser.add_argument(
        "--preview",
        type=int,
        default=5,
        help="Print the first N sample summaries. Use 0 to disable preview output.",
    )
    parser.add_argument(
        "--write_summary",
        action="store_true",
        help="Also save the scan summary to scan_summary.json.",
    )
    return parser


def print_preview(records: List[SampleRecord], limit: int) -> None:
    if limit <= 0 or not records:
        return

    print(f"[INFO] First {min(limit, len(records))} samples:")
    for record in records[:limit]:
        print(
            f"  - {record.sample_id} | slices={record.num_slices} "
            f"| GT dir={record.has_gt_dir} | GT image={record.has_gt_image} "
            f"| sample_status={record.sample_status}"
        )


def print_summary(summary: dict) -> None:
    print(f"[INFO] Total samples      : {summary['total_samples']}")
    print(f"[INFO] Total slices       : {summary['total_slices']}")
    print(f"[INFO] Avg slices/sample  : {summary['avg_slices_per_sample']:.2f}")
    print(f"[INFO] Missing GT dir     : {summary['missing_gt_dir']}")
    print(f"[INFO] Missing GT image   : {summary['missing_gt_image']}")
    print(f"[INFO] Empty ML samples   : {summary['empty_ml']}")
    if summary["dataset_counts"]:
        print("[INFO] Dataset counts:")
        for name, count in sorted(summary["dataset_counts"].items()):
            print(f"  - {name}: {count}")


def main() -> None:
    args = build_parser().parse_args()
    dataset_root = get_dataset_root(PROJECT_ROOT)
    reports_dir = get_reports_dir(PROJECT_ROOT)
    reports_dir.mkdir(parents=True, exist_ok=True)

    manifest_csv = Path(args.manifest_csv) if args.manifest_csv else (reports_dir / "dataset_manifest.csv")
    manifest_json = manifest_csv.with_suffix(".json")
    summary_json = reports_dir / "scan_summary.json"

    if args.incremental and args.rebuild:
        raise ValueError("--incremental and --rebuild cannot be used together.")

    print(f"[INFO] Dataset root  : {dataset_root}")
    print(
        "[INFO] Scan scope    : "
        f"dataset={args.dataset_name or '*'}, "
        f"subset={args.subset_name or '*'}, "
        f"region={args.region_id or '*'}"
    )

    scanned_records = scan_dataset_root(
        dataset_root=dataset_root,
        dataset_name=args.dataset_name,
        subset_name=args.subset_name,
        region_id=args.region_id,
    )

    use_incremental = args.incremental and manifest_csv.exists()
    if use_incremental:
        old_records = load_manifest_csv(manifest_csv)
        final_records = merge_records_with_existing(scanned_records, old_records)
    else:
        final_records = scanned_records

    save_manifest_csv(final_records, manifest_csv)
    print(f"[INFO] CSV saved to : {manifest_csv}")

    if args.save_json:
        save_manifest_json(final_records, manifest_json)
        print(f"[INFO] JSON saved to: {manifest_json}")

    summary = summarize_records(final_records)
    print_summary(summary)
    print_preview(final_records, args.preview)

    if args.write_summary:
        payload = {
            "dataset_root": str(dataset_root),
            "manifest_csv": str(manifest_csv),
            "scan_scope": {
                "dataset_name": args.dataset_name,
                "subset_name": args.subset_name,
                "region_id": args.region_id,
            },
            "incremental": use_incremental,
            "rebuild": args.rebuild,
            "summary": summary,
        }
        with open(summary_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"[INFO] Summary saved: {summary_json}")


if __name__ == "__main__":
    main()
