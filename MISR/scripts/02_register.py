from __future__ import annotations

import argparse
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

CURRENT_DIR = Path(__file__).resolve().parent
MISR_ROOT = CURRENT_DIR.parent
PROJECT_ROOT = MISR_ROOT.parent
sys.path.append(str(MISR_ROOT / "src"))

from preprocess.crop import compute_common_valid_bbox
from preprocess.register_adaptive import (
    build_adaptive_attempts,
    list_images,
    register_stack,
    save_register_meta,
    save_registered_stack,
)
from utils.path_manager import get_registered_output_dir, get_reports_dir
from utils.pipeline_common import (
    clear_image_files,
    filter_rows,
    load_manifest_rows,
    load_sample_ids_file,
    now_str,
    prune_empty_parents,
    resolve_process_workers,
    save_manifest_rows,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Register multi-focus stacks with pure ECC alignment."
    )
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--subset_name", type=str, default=None)
    parser.add_argument("--region_id", type=str, default=None)
    parser.add_argument("--sample_id", type=str, default=None)
    parser.add_argument("--sample_ids_file", type=str, default=None, help="Text file with one sample_id per line.")
    parser.add_argument(
        "--warp_mode",
        type=str,
        default="affine",
        choices=["translation", "euclidean", "affine", "homography"],
    )
    parser.add_argument("--number_of_iterations", type=int, default=1000)
    parser.add_argument("--termination_eps", type=float, default=1e-6)
    parser.add_argument("--gaussian_size", type=int, default=5)
    parser.add_argument("--min_images", type=int, default=2)
    parser.add_argument("--downsample_scale", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=0, help="ECC intra-stack workers.")
    parser.add_argument("--sample_workers", type=int, default=0, help="Parallel workers across samples.")
    parser.add_argument(
        "--drop_large_difference",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Filter out slices whose ECC registration does not converge well enough; drop the sample only when the remaining registered images are fewer than --min_images.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--skip_done",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip samples whose registered outputs already exist.",
    )
    parser.add_argument("--save_meta", action="store_true")
    parser.add_argument("--flush_every", type=int, default=20)
    return parser.parse_args()


def update_status(
    row: dict,
    register_status: str | None = None,
    sample_status: str | None = None,
    error_msg: str = "",
) -> None:
    """Update manifest row fields for the register stage."""

    if register_status is not None:
        row["register_status"] = register_status
    if sample_status is not None:
        row["sample_status"] = sample_status
    row["last_error"] = error_msg
    row["last_update_time"] = now_str()


def registered_output_complete(
    out_dir: Path,
    expected_num: int,
    stage_status: str | None = None,
    min_images: int = 2,
    require_meta: bool = False,
) -> bool:
    if not out_dir.exists():
        return False

    image_files = list_images(out_dir)
    required_num = expected_num if stage_status == "done" else min_images
    if len(image_files) < required_num:
        return False
    if require_meta and not (out_dir / "register_meta.json").exists():
        return False
    return True


def cleanup_register_artifacts(out_dir: Path) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
        prune_empty_parents(out_dir.parent, MISR_ROOT / "outputs" / "registered")


def build_crop_hint(
    sample_id: str,
    image_paths: list[Path],
    registered_images: list,
    threshold: int = 1,
) -> dict | None:
    """
    Compute the common valid region shared by the kept registered slices.
    This avoids later crop steps having to rediscover the same bbox.
    """

    try:
        bbox = compute_common_valid_bbox(registered_images, threshold=threshold)
    except Exception:
        return None

    x1, y1, x2, y2 = [int(v) for v in bbox]
    return {
        "sample_id": sample_id,
        "num_images": len(image_paths),
        "image_names": [path.name for path in image_paths],
        "threshold": int(threshold),
        "bbox_xyxy": [x1, y1, x2, y2],
        "cropped_shape_hw": [y2 - y1, x2 - x1],
        "source": "register_stage_common_valid_region",
    }


def format_ecc_attempt_plan(attempts: list) -> str:
    parts: list[str] = []
    for cfg in attempts:
        parts.append(f"{cfg.warp_mode}({int(cfg.number_of_iterations)})")
    return " -> ".join(parts)


def summarize_ecc_usage(logs: list) -> str:
    usage = Counter()
    for log in logs:
        if getattr(log, "message", "") == "reference image":
            continue
        warp_mode = str(getattr(log, "warp_mode", "") or "unknown")
        iterations = int(getattr(log, "iterations", 0) or 0)
        usage[(warp_mode, iterations)] += 1

    if not usage:
        return "reference_only"

    parts: list[str] = []
    for (warp_mode, iterations), count in sorted(
        usage.items(),
        key=lambda item: (item[0][0], item[0][1], item[1]),
    ):
        if iterations > 0:
            parts.append(f"{warp_mode}({iterations})x{count}")
        else:
            parts.append(f"{warp_mode}x{count}")
    return ", ".join(parts)


def _precheck_row(row: dict, args: argparse.Namespace) -> dict[str, Any]:
    """Cheap validation before dispatching heavier registration work."""

    sample_id = row["sample_id"]
    ml_dir = Path(row["ml_dir"])
    out_dir = get_registered_output_dir(
        PROJECT_ROOT,
        row["dataset_name"],
        row["subset_name"],
        row["region_id"],
    )

    if not ml_dir.exists():
        msg = f"ML dir not found: {ml_dir}"
        return {
            "action": "update_only",
            "sample_id": sample_id,
            "register_status": "error",
            "sample_status": "error",
            "error_msg": msg,
            "print_msg": f"[ERROR] {sample_id}: {msg}",
        }

    image_paths = list_images(ml_dir)
    if len(image_paths) < args.min_images:
        msg = f"less than {args.min_images} images"
        return {
            "action": "update_only",
            "sample_id": sample_id,
            "register_status": "skipped",
            "sample_status": "scanned",
            "error_msg": msg,
            "print_msg": f"[SKIP] {sample_id}: {msg}",
        }

    if args.skip_done and not args.overwrite and row.get("register_status") == "dropped":
        return {
            "action": "skip",
            "sample_id": sample_id,
            "register_status": None,
            "sample_status": None,
            "error_msg": "",
            "print_msg": f"[SKIP] {sample_id}: previously dropped by ECC failure filtering",
        }

    if args.skip_done and not args.overwrite:
        outputs_ok = registered_output_complete(
            out_dir,
            expected_num=len(image_paths),
            stage_status=row.get("register_status"),
            min_images=args.min_images,
            require_meta=args.save_meta,
        )
        if row.get("register_status") in {"done", "partial"} and outputs_ok:
            return {
                "action": "skip",
                "sample_id": sample_id,
                "register_status": None,
                "sample_status": None,
                "error_msg": "",
                "print_msg": f"[SKIP] {sample_id}: register already done",
            }

    return {
        "action": "run",
        "sample_id": sample_id,
        "out_dir": str(out_dir),
    }


def _run_one_sample(task: dict[str, Any]) -> dict[str, Any]:
    """Worker body: register one sample stack, then save outputs and status payload."""

    try:
        sample_start = time.perf_counter()
        import cv2

        try:
            cv2.setNumThreads(1)
        except Exception:
            pass

        row = task["row"]
        sample_id = row["sample_id"]
        ml_dir = Path(row["ml_dir"])
        out_dir = Path(task["out_dir"])

        list_start = time.perf_counter()
        image_paths = list_images(ml_dir)
        list_images_seconds = time.perf_counter() - list_start

        if task["overwrite"]:
            cleanup_register_artifacts(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        ref_idx, registered_images, logs, stack_profile = register_stack(
            image_paths=image_paths,
            warp_mode=task["warp_mode"],
            number_of_iterations=task["number_of_iterations"],
            termination_eps=task["termination_eps"],
            gaussian_size=task["gaussian_size"],
            downsample_scale=task["downsample_scale"],
            num_workers=task["stack_workers"],
        )
        ecc_usage_summary = summarize_ecc_usage(logs)

        failed_indices: list[int] = []
        failed_names: list[str] = []
        usable_indices = list(range(len(image_paths)))
        if task["drop_large_difference"]:
            failed_indices = [
                idx
                for idx, log in enumerate(logs)
                if idx != ref_idx and not bool(getattr(log, "success", False))
            ]
            failed_names = [image_paths[idx].name for idx in failed_indices]
            usable_indices = [idx for idx in range(len(image_paths)) if idx not in failed_indices]

            if len(usable_indices) < int(task["min_images"]):
                cleanup_register_artifacts(out_dir)
                total_seconds = time.perf_counter() - sample_start
                reason = f"usable_images={len(usable_indices)} < {int(task['min_images'])}"
                timing_info = {
                    "list_images_seconds": list_images_seconds,
                    "stack_profile": stack_profile.__dict__,
                    "save_registered_seconds": 0.0,
                    "total_seconds": total_seconds,
                }
                return {
                    "sample_id": sample_id,
                    "register_status": "dropped",
                    "sample_status": "dropped_insufficient_registered_images",
                    "error_msg": reason,
                    "counter_key": "dropped",
                    "timing_info": timing_info,
                    "print_msg": (
                        f"[DROP] {sample_id}: too few registered images remain after filtering ECC failures; "
                        f"usable={len(usable_indices)}; "
                        f"ecc={ecc_usage_summary}; "
                        f"reasons={reason}; "
                        f"total={total_seconds:.2f}s"
                    ),
                }

        saved_image_paths = [image_paths[idx] for idx in usable_indices]
        saved_registered_images = [registered_images[idx] for idx in usable_indices]
        crop_hint = build_crop_hint(
            sample_id=sample_id,
            image_paths=saved_image_paths,
            registered_images=saved_registered_images,
            threshold=1,
        )

        save_start = time.perf_counter()
        clear_image_files(out_dir)
        save_registered_stack(saved_image_paths, saved_registered_images, out_dir)
        if crop_hint is not None:
            write_json(out_dir / "crop_hint.json", crop_hint)
        save_registered_seconds = time.perf_counter() - save_start

        total_seconds = time.perf_counter() - sample_start
        timing_info = {
            "list_images_seconds": list_images_seconds,
            "stack_profile": stack_profile.__dict__,
            "save_registered_seconds": save_registered_seconds,
            "total_seconds": total_seconds,
        }

        if task["save_meta"]:
            save_register_meta(
                image_paths,
                ref_idx,
                logs,
                out_dir,
                extra_meta={
                    "saved_image_names": [path.name for path in saved_image_paths],
                    "dropped_image_names": failed_names,
                    "crop_hint": crop_hint,
                    "timings": timing_info,
                },
            )

        success_num = len(saved_image_paths)
        valid_cc = [float(log.cc) for log in logs if float(log.cc) >= 0]
        mean_cc = (sum(valid_cc) / len(valid_cc)) if valid_cc else -1.0

        stage_status = "done" if success_num == len(logs) else "partial"
        err_msg = ""
        if failed_names:
            err_msg = f"dropped_unaligned_images: {', '.join(failed_names)}"

        return {
            "sample_id": sample_id,
            "register_status": stage_status,
            "sample_status": "registered",
            "error_msg": err_msg,
            "counter_key": "ok" if stage_status == "done" else "partial",
            "timing_info": timing_info,
            "print_msg": (
                f"[OK] {sample_id}: images={len(image_paths)}, ref={image_paths[ref_idx].name}, "
                f"kept={success_num}/{len(logs)}, mean_cc={mean_cc:.4f}, "
                f"dropped_slices={len(failed_names)}, "
                f"status={stage_status}; ecc={ecc_usage_summary}; total={total_seconds:.2f}s"
            ),
        }
    except Exception as exc:
        return {
            "sample_id": task["row"].get("sample_id", "unknown"),
            "register_status": "error",
            "sample_status": "error",
            "error_msg": str(exc),
            "counter_key": "error",
            "print_msg": f"[ERROR] {task['row'].get('sample_id', 'unknown')}: {exc}",
        }


def _apply_result_to_row(row: dict, result: dict[str, Any]) -> None:
    update_status(
        row,
        register_status=result.get("register_status"),
        sample_status=result.get("sample_status"),
        error_msg=result.get("error_msg", ""),
    )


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

    row_map = {row["sample_id"]: row for row in target_rows}
    total = 0
    ok_count = 0
    partial_count = 0
    dropped_count = 0
    skip_count = 0
    error_count = 0
    processed_since_flush = 0
    runnable_tasks: list[dict[str, Any]] = []
    timing_totals = {"total_seconds": 0.0}
    timing_count = 0

    def _accumulate_timing(result: dict[str, Any]) -> None:
        nonlocal timing_count
        timing = result.get("timing_info")
        if not timing:
            return
        timing_count += 1
        timing_totals["total_seconds"] += float(timing.get("total_seconds", 0.0))

    for row in target_rows:
        total += 1
        pre = _precheck_row(row, args)
        if pre["action"] == "skip":
            print(pre["print_msg"])
            skip_count += 1
            continue

        if pre["action"] == "update_only":
            _apply_result_to_row(row, pre)
            print(pre["print_msg"])
            if pre["register_status"] == "error":
                error_count += 1
            else:
                skip_count += 1
            processed_since_flush += 1
            if processed_since_flush >= args.flush_every:
                save_manifest_rows(manifest_csv, rows)
                processed_since_flush = 0
            continue

        runnable_tasks.append(
            {
                "row": dict(row),
                "out_dir": pre["out_dir"],
                "overwrite": args.overwrite,
                "save_meta": args.save_meta,
                "warp_mode": args.warp_mode,
                "number_of_iterations": args.number_of_iterations,
                "termination_eps": args.termination_eps,
                "gaussian_size": args.gaussian_size,
                "downsample_scale": args.downsample_scale,
                "drop_large_difference": args.drop_large_difference,
                "min_images": args.min_images,
            }
        )

    sample_workers = resolve_process_workers(args.sample_workers, len(runnable_tasks))
    stack_workers = args.num_workers if sample_workers <= 1 else 1
    for task in runnable_tasks:
        task["stack_workers"] = stack_workers

    if runnable_tasks:
        ecc_attempt_plan = format_ecc_attempt_plan(
            build_adaptive_attempts(
                preferred_mode=args.warp_mode,
                number_of_iterations=args.number_of_iterations,
                termination_eps=args.termination_eps,
                gaussian_size=args.gaussian_size,
            )
        )
        print(
            f"[INFO] Parallel config (02_register): "
            f"sample_workers={sample_workers}, intra_stack_workers={stack_workers}"
        )
        print(f"[INFO] ECC plan (02_register): {ecc_attempt_plan}")

    if sample_workers <= 1:
        for task in runnable_tasks:
            result = _run_one_sample(task)
            row = row_map[result["sample_id"]]
            _apply_result_to_row(row, result)
            _accumulate_timing(result)
            print(result["print_msg"])
            if result["counter_key"] == "ok":
                ok_count += 1
            elif result["counter_key"] == "partial":
                partial_count += 1
            elif result["counter_key"] == "dropped":
                dropped_count += 1
            else:
                error_count += 1
            processed_since_flush += 1
            if processed_since_flush >= args.flush_every:
                save_manifest_rows(manifest_csv, rows)
                processed_since_flush = 0
    else:
        with ProcessPoolExecutor(max_workers=sample_workers) as executor:
            future_to_sample = {
                executor.submit(_run_one_sample, task): task["row"]["sample_id"]
                for task in runnable_tasks
            }
            for future in as_completed(future_to_sample):
                sample_id = future_to_sample[future]
                try:
                    result = future.result()
                except Exception as exc:
                    result = {
                        "sample_id": sample_id,
                        "register_status": "error",
                        "sample_status": "error",
                        "error_msg": str(exc),
                        "counter_key": "error",
                        "print_msg": f"[ERROR] {sample_id}: worker crashed: {exc}",
                    }
                row = row_map[sample_id]
                _apply_result_to_row(row, result)
                _accumulate_timing(result)
                print(result["print_msg"])
                if result["counter_key"] == "ok":
                    ok_count += 1
                elif result["counter_key"] == "partial":
                    partial_count += 1
                elif result["counter_key"] == "dropped":
                    dropped_count += 1
                else:
                    error_count += 1
                processed_since_flush += 1
                if processed_since_flush >= args.flush_every:
                    save_manifest_rows(manifest_csv, rows)
                    processed_since_flush = 0

    save_manifest_rows(manifest_csv, rows)
    print("\n[SUMMARY]")
    print(f"Matched : {len(target_rows)}")
    print(f"Visited : {total}")
    print(f"OK      : {ok_count}")
    print(f"Partial : {partial_count}")
    print(f"Dropped : {dropped_count}")
    print(f"Skip    : {skip_count}")
    print(f"Error   : {error_count}")
    if timing_count > 0:
        print("[TIMING AVG]")
        print("  total={:.2f}s".format(timing_totals["total_seconds"] / timing_count))


if __name__ == "__main__":
    main()
