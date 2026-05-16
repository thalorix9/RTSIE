from __future__ import annotations

import argparse
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

CURRENT_DIR = Path(__file__).resolve().parent
MISR_ROOT = CURRENT_DIR.parent
PROJECT_ROOT = MISR_ROOT.parent
sys.path.append(str(MISR_ROOT / "src"))

from fusion.build_pseudo_gt import build_pseudo_gt, build_pseudo_gt_and_mask
from utils.path_manager import (
    get_dataset_gt_dir,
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
    prune_empty_parents,
    read_color_image,
    resolve_process_workers,
    save_image,
    save_manifest_rows,
)

FUSION_METHOD = "confidence_guided_pyramid"
FUSED_IMAGE_NAME = "fused.png"
FUSION_WEIGHT_PACK_NAME = "fusion_weight_pack.npz"
FUSION_WEIGHT_STATS_NAME = "fusion_weight_stats.json"
OPTIONAL_GT_FILES = [
    "ignore_mask.png",
    "artifact_mask.png",
    "artifact_overlap_mask.png",
    "structure_loss_mask.png",
    "structure_focus_mask.png",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build pseudo GT directly into dataset GT directory."
    )
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--subset_name", type=str, default=None)
    parser.add_argument("--region_id", type=str, default=None)
    parser.add_argument("--sample_id", type=str, default=None)
    parser.add_argument("--sample_ids_file", type=str, default=None, help="Text file with one sample_id per line.")
    parser.add_argument("--cleanup_temp", action="store_true")
    parser.add_argument("--save_artifact_masks", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--skip_done",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip samples whose GT outputs already exist.",
    )
    parser.add_argument("--flush_every", type=int, default=20)
    parser.add_argument("--sample_workers", type=int, default=0, help="Parallel workers across samples. 0 means auto.")
    parser.add_argument(
        "--evaluation_mode",
        type=str,
        choices=["simple", "full"],
        default="simple",
        help="Evaluation metrics mode when quality checks are enabled.",
    )
    parser.add_argument(
        "--run_quality_checks",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run artifact checks, evaluation metrics, review, and ignore-mask export. Disabled by default for speed.",
    )
    parser.add_argument(
        "--simple_mode",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use simplified quality-check path when --run_quality_checks is enabled.",
    )
    return parser.parse_args()


def update_status(
    row: dict,
    export_status: str | None = None,
    sample_status: str | None = None,
    error_msg: str = "",
) -> None:
    if export_status is not None:
        row["export_status"] = export_status
    if sample_status is not None:
        row["sample_status"] = sample_status
    row["last_error"] = error_msg
    row["last_update_time"] = now_str()


def safe_rmtree(path: Path, stop_at: Path | None = None) -> None:
    if path.exists():
        shutil.rmtree(path)
        if stop_at is not None:
            prune_empty_parents(path.parent, stop_at)


def remove_optional_gt_files(gt_dir: Path) -> None:
    for name in OPTIONAL_GT_FILES:
        path = gt_dir / name
        if path.exists():
            path.unlink()


def gt_complete(gt_dir: Path, require_quality_outputs: bool) -> bool:
    required = [gt_dir / "pseudo_gt.png", gt_dir / "meta.json"]
    if require_quality_outputs:
        required.append(gt_dir / "ignore_mask.png")
    return all(path.exists() for path in required)


def get_fused_image_path(fused_dir: Path) -> Path:
    return fused_dir / FUSED_IMAGE_NAME


def load_fusion_weight_outputs(fused_dir: Path) -> tuple[dict | None, dict | None]:
    weight_pack_path = fused_dir / FUSION_WEIGHT_PACK_NAME
    weight_stats_path = fused_dir / FUSION_WEIGHT_STATS_NAME

    weight_maps = None
    if weight_pack_path.exists():
        with np.load(weight_pack_path) as data:
            weight_maps = {key: data[key] for key in data.files}

    weight_stats = None
    if weight_stats_path.exists():
        with open(weight_stats_path, "r", encoding="utf-8") as f:
            weight_stats = json.load(f)

    return weight_maps, weight_stats


def build_minimal_meta(meta: dict, primary_weight_stats: dict | None) -> dict:
    minimal_meta = {
        "sample_id": meta.get("sample_id"),
        "dataset_name": meta.get("dataset_name"),
        "subset_name": meta.get("subset_name"),
        "region_id": meta.get("region_id"),
        "gt_dir": meta.get("gt_dir"),
        "source_stack_dir": meta.get("source_stack_dir"),
        "available_candidates": meta.get("available_candidates", []),
        "direct_export": True,
        "num_images": meta.get("num_images"),
        "weight_pack_available": meta.get("weight_pack_available"),
        "primary_method": meta.get("primary_method"),
        "candidate_names": meta.get("candidate_names"),
        "candidate_count": meta.get("candidate_count"),
        "uncertainty_mode": meta.get("uncertainty_mode"),
        "confidence_summary": meta.get("confidence_summary"),
        "runtime_mode": meta.get("runtime_mode"),
    }
    if primary_weight_stats is not None:
        minimal_meta["fusion_weight_stats"] = primary_weight_stats
    return {key: value for key, value in minimal_meta.items() if value is not None}


def process_one_sample(
    row: dict,
    project_root_str: str,
    cleanup_temp: bool,
    save_artifact_masks: bool,
    run_quality_checks: bool = False,
    simple_mode: bool = True,
    evaluation_mode: str = "simple",
) -> dict:
    project_root = Path(project_root_str)
    cv2.setNumThreads(1)
    try:
        gt_dir = get_dataset_gt_dir(
            project_root,
            row["dataset_name"],
            row["subset_name"],
            row["region_id"],
        )
        gt_dir.mkdir(parents=True, exist_ok=True)

        decision_dir = get_decision_map_output_dir(
            project_root,
            row["dataset_name"],
            row["subset_name"],
            row["region_id"],
        )
        decision_map = None
        confidence_map = None
        if run_quality_checks:
            pack_path = decision_dir / "decision_pack.npz"
            with np.load(pack_path) as data:
                decision_map = data["decision_map"].astype(np.int32)
                confidence_map = data["confidence_map"].astype(np.float32)

        candidates = {}
        primary_weight_maps = None
        primary_weight_stats = None
        fused_dir = get_fused_output_dir(
            project_root,
            FUSION_METHOD,
            row["dataset_name"],
            row["subset_name"],
            row["region_id"],
        )
        img_path = get_fused_image_path(fused_dir)
        if img_path.exists():
            candidates[FUSION_METHOD] = read_color_image(img_path)
            primary_weight_maps, primary_weight_stats = load_fusion_weight_outputs(fused_dir)

        if not candidates:
            return {
                "status": "skipped",
                "sample_status": None,
                "error_msg": "no fused candidates found",
                "log": f"[SKIP] {row['sample_id']}: no fused candidates found",
            }

        stack_dir = get_effective_stack_dir(
            project_root,
            row["dataset_name"],
            row["subset_name"],
            row["region_id"],
            fallback_ml_dir=row["ml_dir"],
        )
        stack_image_paths = list_stack_images(stack_dir)
        num_images = len(stack_image_paths)
        if num_images < 2:
            return {
                "status": "skipped",
                "sample_status": None,
                "error_msg": "less than 2 valid stack images",
                "log": f"[SKIP] {row['sample_id']}: less than 2 valid stack images",
            }

        if run_quality_checks:
            source_images = [read_color_image(p) for p in stack_image_paths]
            pseudo_gt, ignore_mask, meta = build_pseudo_gt_and_mask(
                candidates=candidates,
                confidence_map=confidence_map,
                decision_map=decision_map,
                weight_maps=primary_weight_maps,
            )
        else:
            source_images = None
            ignore_mask = None
            pseudo_gt, meta = build_pseudo_gt(
                candidates=candidates,
                confidence_map=confidence_map,
            )

        save_image(gt_dir / "pseudo_gt.png", pseudo_gt)

        meta.update(
            {
                "sample_id": row["sample_id"],
                "dataset_name": row["dataset_name"],
                "subset_name": row["subset_name"],
                "region_id": row["region_id"],
                "gt_dir": str(gt_dir),
                "source_stack_dir": str(stack_dir),
                "available_candidates": list(candidates.keys()),
                "direct_export": True,
                "num_images": num_images,
                "weight_pack_available": primary_weight_maps is not None,
                "runtime_mode": {
                    "run_quality_checks": bool(run_quality_checks),
                    "simple_mode": bool(simple_mode),
                    "evaluation_mode": evaluation_mode,
                },
            }
        )
        if primary_weight_stats is not None:
            meta["fusion_weight_stats"] = primary_weight_stats

        if run_quality_checks:
            from qc.artifact_check import analyze_artifacts
            from qc.confidence import refine_ignore_mask
            from qc.evaluation_metrics import compute_evaluation_metrics
            from qc.reviewer import review_sample

            primary_img = candidates[meta["primary_method"]]
            artifact_source_images = None if simple_mode else source_images
            artifact_info = analyze_artifacts(
                decision_map=decision_map,
                primary_img=primary_img,
                source_images=artifact_source_images,
                confidence_map=confidence_map,
                final_img=pseudo_gt,
                weight_maps=primary_weight_maps,
                artifact_percentile=90.0,
                boundary_dilate_ksize=3,
            )

            ignore_mask_before_artifact = ignore_mask.copy()
            ignore_mask = np.maximum(ignore_mask, artifact_info["overlap_mask"])
            ignore_mask = np.maximum(ignore_mask, artifact_info["structure_loss_mask"])
            ignore_mask = refine_ignore_mask(
                ignore_mask,
                median_ksize=3 if simple_mode else 5,
                morph_kernel_size=3 if simple_mode else 5,
                min_component_area=256,
            )

            evaluation_metrics = compute_evaluation_metrics(
                source_images=source_images,
                fused_img=pseudo_gt,
                decision_map=decision_map,
                source_names=[p.name for p in stack_image_paths],
                mode=evaluation_mode,
            )

            save_image(gt_dir / "ignore_mask.png", ignore_mask)

            if save_artifact_masks:
                save_image(gt_dir / "artifact_mask.png", artifact_info["artifact_mask"])
                save_image(gt_dir / "artifact_overlap_mask.png", artifact_info["overlap_mask"])
                save_image(gt_dir / "structure_loss_mask.png", artifact_info["structure_loss_mask"])
                save_image(gt_dir / "structure_focus_mask.png", artifact_info["structure_focus_mask"])

            meta["ignore_ratio_before_artifact_merge"] = float((ignore_mask_before_artifact > 0).mean())
            meta["ignore_ratio"] = float((ignore_mask > 0).mean())
            meta["ignore_components"] = {
                **meta.get("ignore_components", {}),
                "artifact_overlap_ratio": artifact_info["overlap_mask_summary"]["positive_ratio"],
                "structure_loss_ratio": artifact_info["structure_loss_mask_summary"]["positive_ratio"],
            }
            meta["artifact_check"] = {
                "artifact_score": artifact_info["artifact_score"],
                "boundary_artifact_score": artifact_info["boundary_artifact_score"],
                "border_residue_score": artifact_info["border_residue_score"],
                "weight_uncertainty_score": artifact_info["weight_uncertainty_score"],
                "structure_loss_score": artifact_info["structure_loss_score"],
                "structure_preservation_score": artifact_info["structure_preservation_score"],
                "lowconf_overlap_score": artifact_info["lowconf_overlap_score"],
                "artifact_mask_ratio": artifact_info["artifact_mask_summary"]["positive_ratio"],
                "overlap_mask_ratio": artifact_info["overlap_mask_summary"]["positive_ratio"],
                "structure_loss_mask_ratio": artifact_info["structure_loss_mask_summary"]["positive_ratio"],
                "structure_focus_ratio": artifact_info["structure_focus_mask_summary"]["positive_ratio"],
            }
            meta["evaluation_metrics"] = evaluation_metrics

            review_info = review_sample(meta=meta, artifact_info=artifact_info)
            meta["review"] = review_info
            fusion_info = evaluation_metrics.get("fusion_information_preservation", {})
            qabf = fusion_info.get("qabf")
            qabf_text = "na" if qabf is None else f"{float(qabf):.4f}"
            ssim_ref = evaluation_metrics.get("reference_similarity", {}).get("ssim")
            ssim_ref_text = "na" if ssim_ref is None else f"{float(ssim_ref):.4f}"
            meta_to_save = meta
        else:
            remove_optional_gt_files(gt_dir)
            meta_to_save = build_minimal_meta(meta, primary_weight_stats)

        with open(gt_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta_to_save, f, indent=2, ensure_ascii=False)

        if cleanup_temp:
            safe_rmtree(decision_dir, project_root / "MISR" / "outputs" / "decision_maps")
            safe_rmtree(fused_dir, project_root / "MISR" / "outputs" / "fused")

        return {
            "status": "done",
            "sample_status": "gt_exported",
            "error_msg": "",
            "log": (
                f"[OK] {row['sample_id']}: primary={meta['primary_method']}, "
                f"mode={'full' if run_quality_checks else 'minimal'}, "
                + (
                    "gt_only_exported"
                    if not run_quality_checks
                    else (
                        f"ignore_ratio={meta['ignore_ratio']:.4f}, "
                        f"struct_loss={artifact_info['structure_loss_score']:.4f}, "
                        f"qabf={qabf_text}, "
                        f"ssim_ref={ssim_ref_text}, "
                        f"review={meta['review']['review_status']}, score={meta['review']['review_score']}"
                    )
                )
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
    run_quality_checks = bool(args.run_quality_checks)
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
        with_index=True,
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

    for row_idx, row in target_rows:
        total += 1
        sample_id = row["sample_id"]

        if row.get("fusion_status") != "done":
            msg = f"fusion_status={row.get('fusion_status', '')}, skip pseudo GT"
            update_status(row, export_status="skipped", error_msg=msg)
            print(f"[SKIP] {sample_id}: {msg}")
            skip_count += 1
            processed_since_flush += 1
        else:
            gt_dir = get_dataset_gt_dir(
                PROJECT_ROOT,
                row["dataset_name"],
                row["subset_name"],
                row["region_id"],
            )
            gt_dir.mkdir(parents=True, exist_ok=True)
            if (
                args.skip_done
                and not args.overwrite
                and row.get("export_status") == "done"
                and gt_complete(gt_dir, require_quality_outputs=run_quality_checks)
            ):
                print(f"[SKIP] {sample_id}: GT already done")
                skip_count += 1
            else:
                if run_quality_checks:
                    decision_dir = get_decision_map_output_dir(
                        PROJECT_ROOT,
                        row["dataset_name"],
                        row["subset_name"],
                        row["region_id"],
                    )
                    pack_path = decision_dir / "decision_pack.npz"
                    if not pack_path.exists():
                        msg = "decision_pack.npz not found"
                        update_status(row, export_status="error", sample_status="error", error_msg=msg)
                        print(f"[ERROR] {sample_id}: {msg}")
                        error_count += 1
                        processed_since_flush += 1
                        if processed_since_flush >= args.flush_every:
                            save_manifest_rows(manifest_csv, rows)
                            processed_since_flush = 0
                        continue

                fused_dir = get_fused_output_dir(
                    PROJECT_ROOT,
                    FUSION_METHOD,
                    row["dataset_name"],
                    row["subset_name"],
                    row["region_id"],
                )
                if not get_fused_image_path(fused_dir).exists():
                    msg = "no fused candidates found"
                    update_status(row, export_status="skipped", error_msg=msg)
                    print(f"[SKIP] {sample_id}: {msg}")
                    skip_count += 1
                    processed_since_flush += 1
                else:
                    pending_jobs.append((row_idx, dict(row)))

        if processed_since_flush >= args.flush_every:
            save_manifest_rows(manifest_csv, rows)
            processed_since_flush = 0

    if pending_jobs:
        sample_workers = resolve_process_workers(int(args.sample_workers), len(pending_jobs), cap=8)
        if args.cleanup_temp and sample_workers > 1:
            print(
                "[INFO] Parallel config (06_build_pseudo_gt): "
                "cleanup_temp requested inside stage, forcing sample_workers=1"
            )
            sample_workers = 1
        print(f"[INFO] Parallel config (06_build_pseudo_gt): sample_workers={sample_workers}")
        with ProcessPoolExecutor(max_workers=sample_workers) as executor:
            future_to_row_idx = {
                executor.submit(
                    process_one_sample,
                    job_row,
                    str(PROJECT_ROOT),
                    args.cleanup_temp,
                    args.save_artifact_masks,
                    run_quality_checks,
                    args.simple_mode,
                    args.evaluation_mode,
                ): row_idx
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

                if result["status"] == "done":
                    update_status(row, export_status="done", sample_status=result.get("sample_status"), error_msg=result.get("error_msg", ""))
                    ok_count += 1
                elif result["status"] == "skipped":
                    update_status(row, export_status="skipped", sample_status=result.get("sample_status"), error_msg=result.get("error_msg", ""))
                    skip_count += 1
                else:
                    update_status(row, export_status="error", sample_status=result.get("sample_status", "error"), error_msg=result.get("error_msg", ""))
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
