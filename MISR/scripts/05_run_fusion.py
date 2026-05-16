from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

CURRENT_DIR = Path(__file__).resolve().parent
MISR_ROOT = CURRENT_DIR.parent
PROJECT_ROOT = MISR_ROOT.parent
sys.path.append(str(MISR_ROOT / "src"))

from fusion.confidence_guided_pyramid import fuse_by_confidence_guided_pyramid
from utils.path_manager import (
    get_decision_map_output_dir,
    get_effective_stack_dir,
    get_fused_output_dir,
    get_reports_dir,
)
from utils.pipeline_common import (
    filter_rows,
    list_stack_images,
    load_sample_ids_file,
    load_manifest_rows,
    now_str,
    read_color_image,
    resolve_process_workers,
    save_image,
    save_manifest_rows,
)

PYRAMID_LEVELS = 4
PYRAMID_MASK_BLUR_KSIZE = 9
CONFIDENCE_LOW_PERCENTILE = 10.0
CONFIDENCE_HIGH_PERCENTILE = 95.0
FUSION_METHOD = "confidence_guided_pyramid"
FUSED_IMAGE_NAME = "fused.png"
FUSION_WEIGHT_PACK_NAME = "fusion_weight_pack.npz"
FUSION_WEIGHT_STATS_NAME = "fusion_weight_stats.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run classical candidate fusion from cropped stack outputs and decision pack."
    )
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--subset_name", type=str, default=None)
    parser.add_argument("--region_id", type=str, default=None)
    parser.add_argument("--sample_id", type=str, default=None)
    parser.add_argument("--sample_ids_file", type=str, default=None, help="Text file with one sample_id per line.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--skip_done",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip samples with completed fusion outputs.",
    )
    parser.add_argument("--flush_every", type=int, default=20)
    parser.add_argument("--sample_workers", type=int, default=0, help="Parallel workers across samples. 0 means auto.")
    return parser.parse_args()


def update_status(
    row: dict,
    fusion_status: str | None = None,
    sample_status: str | None = None,
    error_msg: str = "",
) -> None:
    if fusion_status is not None:
        row["fusion_status"] = fusion_status
    if sample_status is not None:
        row["sample_status"] = sample_status
    row["last_error"] = error_msg
    row["last_update_time"] = now_str()


def fused_outputs_complete(project_root: Path, row: dict) -> bool:
    out_dir = get_fused_output_dir(
        project_root,
        FUSION_METHOD,
        row["dataset_name"],
        row["subset_name"],
        row["region_id"],
    )
    return (
        (out_dir / FUSED_IMAGE_NAME).exists()
        and (out_dir / FUSION_WEIGHT_PACK_NAME).exists()
        and (out_dir / FUSION_WEIGHT_STATS_NAME).exists()
    )


def save_fusion_weight_outputs(
    out_dir: Path,
    debug_info: dict,
    image_names: list[str],
) -> dict:
    weight_pack_path = out_dir / FUSION_WEIGHT_PACK_NAME
    np.savez_compressed(
        weight_pack_path,
        selected_weight_map=debug_info["selected_weight_map"].astype(np.float16),
        weight_margin_map=debug_info["weight_margin_map"].astype(np.float16),
        weight_entropy_map=debug_info["weight_entropy_map"].astype(np.float16),
        dominant_index_map=debug_info["dominant_index_map"],
        source_weight_mean=debug_info["source_weight_mean"].astype(np.float32),
    )

    dominant_indices = debug_info["dominant_index_map"].reshape(-1).astype(np.int64)
    unique_ids, unique_counts = np.unique(dominant_indices, return_counts=True)
    dominant_index_histogram = {
        str(int(idx)): int(count)
        for idx, count in zip(unique_ids.tolist(), unique_counts.tolist())
    }

    weight_stats = {
        "image_names": list(image_names),
        "num_images": int(len(image_names)),
        "selected_weight_mean": float(debug_info["selected_weight_mean"]),
        "selected_weight_p10": float(debug_info["selected_weight_p10"]),
        "selected_weight_p50": float(debug_info["selected_weight_p50"]),
        "selected_weight_p90": float(debug_info["selected_weight_p90"]),
        "weight_margin_mean": float(debug_info["weight_margin_mean"]),
        "weight_margin_p10": float(debug_info["weight_margin_p10"]),
        "weight_margin_p50": float(debug_info["weight_margin_p50"]),
        "weight_margin_p90": float(debug_info["weight_margin_p90"]),
        "weight_entropy_mean": float(debug_info["weight_entropy_mean"]),
        "weight_entropy_p10": float(debug_info["weight_entropy_p10"]),
        "weight_entropy_p50": float(debug_info["weight_entropy_p50"]),
        "weight_entropy_p90": float(debug_info["weight_entropy_p90"]),
        "source_weight_mean": [float(v) for v in debug_info["source_weight_mean"].tolist()],
        "dominant_index_histogram": dominant_index_histogram,
        "fusion_parameters": {
            "levels": int(debug_info["levels"]),
            "mask_blur_ksize": int(debug_info["mask_blur_ksize"]),
            "confidence_low_percentile": float(debug_info["confidence_low_percentile"]),
            "confidence_high_percentile": float(debug_info["confidence_high_percentile"]),
        },
    }

    with open(out_dir / FUSION_WEIGHT_STATS_NAME, "w", encoding="utf-8") as f:
        json.dump(weight_stats, f, indent=2, ensure_ascii=False)

    return weight_stats


def process_one_sample(row: dict) -> dict:
    project_root = PROJECT_ROOT
    cv2.setNumThreads(1)
    try:
        stack_dir = get_effective_stack_dir(
            project_root,
            row["dataset_name"],
            row["subset_name"],
            row["region_id"],
            fallback_ml_dir=row["ml_dir"],
        )
        decision_dir = get_decision_map_output_dir(
            project_root,
            row["dataset_name"],
            row["subset_name"],
            row["region_id"],
        )
        pack_path = decision_dir / "decision_pack.npz"
        image_paths = list_stack_images(stack_dir)
        image_names = [p.name for p in image_paths]
        images = [read_color_image(p) for p in image_paths]
        if len(images) < 2:
            return {
                "status": "skipped",
                "sample_status": None,
                "error_msg": "less than 2 valid stack images",
                "log": f"[SKIP] {row['sample_id']}: less than 2 valid stack images",
            }

        with np.load(pack_path) as data:
            decision_map = data["decision_map"].astype(np.int32)
            confidence_map = data["confidence_map"].astype(np.float32)

        h, w = images[0].shape[:2]
        if decision_map.shape != (h, w):
            raise ValueError(f"Decision map shape mismatch: {decision_map.shape} vs {(h, w)}")

        fused, debug_info = fuse_by_confidence_guided_pyramid(
            images=images,
            decision_map=decision_map,
            confidence_map=confidence_map,
            levels=PYRAMID_LEVELS,
            mask_blur_ksize=PYRAMID_MASK_BLUR_KSIZE,
            confidence_low_percentile=CONFIDENCE_LOW_PERCENTILE,
            confidence_high_percentile=CONFIDENCE_HIGH_PERCENTILE,
            return_debug=True,
        )

        out_dir = get_fused_output_dir(
            project_root,
            FUSION_METHOD,
            row["dataset_name"],
            row["subset_name"],
            row["region_id"],
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        save_image(out_dir / FUSED_IMAGE_NAME, fused)
        weight_stats = save_fusion_weight_outputs(out_dir, debug_info, image_names)

        return {
            "status": "done",
            "sample_status": "fused",
            "error_msg": "",
            "log": (
                f"[OK] {row['sample_id']}: method={FUSION_METHOD}, "
                f"selected_w_mean={weight_stats['selected_weight_mean']:.4f}, "
                f"entropy_mean={weight_stats['weight_entropy_mean']:.4f}"
            ),
        }
    except Exception as e:
        return {
            "status": "error",
            "sample_status": "error",
            "error_msg": str(e),
            "log": f"[ERROR] {row['sample_id']}: {e}",
        }


def main() -> None:
    args = parse_args()
    manifest_csv = get_reports_dir(PROJECT_ROOT) / "dataset_manifest.csv"
    rows = load_manifest_rows(manifest_csv)
    sample_ids = load_sample_ids_file(args.sample_ids_file)
    target_rows = filter_rows(
        rows,
        dataset_name=args.dataset_name,
        subset_name=args.subset_name,
        region_id=args.region_id,
        sample_id=args.sample_id,
        sample_ids=sample_ids,
    )

    if not target_rows:
        print("[INFO] No matched samples.")
        return

    total = 0
    ok_count = 0
    skip_count = 0
    error_count = 0
    processed_since_flush = 0
    pending_jobs: list[tuple[int, dict]] = []

    filtered_with_index = filter_rows(
        rows,
        dataset_name=args.dataset_name,
        subset_name=args.subset_name,
        region_id=args.region_id,
        sample_id=args.sample_id,
        sample_ids=sample_ids,
        with_index=True,
    )

    for row_idx, row in filtered_with_index:
        total += 1
        sample_id = row["sample_id"]
        if row.get("decision_status") != "done":
            msg = f"decision_status={row.get('decision_status', '')}, skip fusion"
            update_status(row, fusion_status="skipped", error_msg=msg)
            print(f"[SKIP] {sample_id}: {msg}")
            skip_count += 1
            processed_since_flush += 1
        elif args.skip_done and not args.overwrite and row.get("fusion_status") == "done" and fused_outputs_complete(PROJECT_ROOT, row):
            print(f"[SKIP] {sample_id}: fusion already done")
            skip_count += 1
        else:
            decision_dir = get_decision_map_output_dir(
                PROJECT_ROOT,
                row["dataset_name"],
                row["subset_name"],
                row["region_id"],
            )
            pack_path = decision_dir / "decision_pack.npz"
            if not pack_path.exists():
                msg = "decision_pack.npz not found"
                update_status(row, fusion_status="error", sample_status="error", error_msg=msg)
                print(f"[ERROR] {sample_id}: {msg}")
                error_count += 1
                processed_since_flush += 1
            else:
                stack_dir = get_effective_stack_dir(
                    PROJECT_ROOT,
                    row["dataset_name"],
                    row["subset_name"],
                    row["region_id"],
                    fallback_ml_dir=row["ml_dir"],
                )
                image_paths = list_stack_images(stack_dir)
                if len(image_paths) < 2:
                    msg = "less than 2 valid stack images"
                    update_status(row, fusion_status="skipped", error_msg=msg)
                    print(f"[SKIP] {sample_id}: {msg}")
                    skip_count += 1
                    processed_since_flush += 1
                else:
                    pending_jobs.append((row_idx, dict(row)))

        if processed_since_flush >= args.flush_every:
            save_manifest_rows(manifest_csv, rows)
            processed_since_flush = 0

    sample_workers = resolve_process_workers(int(args.sample_workers), len(pending_jobs), cap=8)
    if pending_jobs:
        print(f"[INFO] Parallel config (05_run_fusion): sample_workers={sample_workers}")
        with ProcessPoolExecutor(max_workers=sample_workers) as executor:
            future_to_row_idx = {
                executor.submit(process_one_sample, job_row): row_idx
                for row_idx, job_row in pending_jobs
            }
            for future in as_completed(future_to_row_idx):
                row_idx = future_to_row_idx[future]
                row = rows[row_idx]
                try:
                    result = future.result()
                except Exception as e:
                    result = {
                        "status": "error",
                        "sample_status": "error",
                        "error_msg": str(e),
                        "log": f"[ERROR] {row['sample_id']}: {e}",
                    }

                status = result["status"]
                if status == "done":
                    update_status(row, fusion_status="done", sample_status=result.get("sample_status"), error_msg=result.get("error_msg", ""))
                    ok_count += 1
                elif status == "skipped":
                    update_status(row, fusion_status="skipped", sample_status=result.get("sample_status"), error_msg=result.get("error_msg", ""))
                    skip_count += 1
                else:
                    update_status(row, fusion_status="error", sample_status=result.get("sample_status", "error"), error_msg=result.get("error_msg", ""))
                    error_count += 1

                print(result["log"])
                processed_since_flush += 1
                if processed_since_flush >= args.flush_every:
                    save_manifest_rows(manifest_csv, rows)
                    processed_since_flush = 0

    save_manifest_rows(manifest_csv, rows)
    print("\n[SUMMARY]")
    print(f"Matched : {len(target_rows)}")
    print(f"Visited : {total}")
    print(f"OK      : {ok_count}")
    print(f"Skip    : {skip_count}")
    print(f"Error   : {error_count}")


if __name__ == "__main__":
    main()
