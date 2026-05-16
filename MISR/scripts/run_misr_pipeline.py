from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List

CURRENT_DIR = Path(__file__).resolve().parent
MISR_ROOT = CURRENT_DIR.parent
PROJECT_ROOT = MISR_ROOT.parent
sys.path.append(str(MISR_ROOT / "src"))

from utils.path_manager import (
    get_cropped_output_dir,
    get_decision_map_output_dir,
    get_fused_output_dir,
    get_reports_dir,
)
from utils.pipeline_common import filter_rows, load_manifest_rows, prune_empty_parents

FOCUS_METHOD_CHOICES = [
    "tenengrad",
    "laplacian",
    "mixed_ten_lap",
    "ridge_hessian",
    "mixed_ten_lap_ridge",
]
REGISTER_WARP_CHOICES = ["translation", "euclidean", "affine", "homography"]
STEP_SCRIPT_NAMES = {
    "scan": "01_scan_dataset.py",
    "register": "02_register.py",
    "crop": "03_crop_registered_stack.py",
    "focus": "04_compute_focus_map.py",
    "fusion": "05_run_fusion.py",
    "export": "06_build_pseudo_gt.py",
}
FUSION_METHOD = "confidence_guided_pyramid"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the MISR pseudo-GT pipeline (01~06) with optional batch scheduling."
    )
    parser.add_argument("--dataset_name", type=str, required=True, help="Dataset name, e.g. MultiLayerImages-1")
    parser.add_argument("--subset_name", type=str, default=None, help="Subset name. Omit to run all subsets in the dataset.")
    parser.add_argument("--region_id", type=str, default=None, help="Optional region filter.")
    parser.add_argument("--sample_id", type=str, default=None, help="Optional single-sample filter.")
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Number of samples per batch. Set <= 0 to disable batch scheduling.",
    )
    parser.add_argument(
        "--cleanup_temp",
        action="store_true",
        help="Clean cropped/decision/fusion intermediate outputs after the pipeline run. In batch mode this is always enabled.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Pass --overwrite to steps 02~06")
    parser.add_argument("--skip_scan", action="store_true", help="Skip 01_scan_dataset.py")
    parser.add_argument(
        "--focus_method",
        type=str,
        default="mixed_ten_lap",
        choices=FOCUS_METHOD_CHOICES,
        help="Pass --focus_method to 04_compute_focus_map.py",
    )
    parser.add_argument("--save_register_meta", action="store_true", help="Pass --save_meta to 02_register.py")
    parser.add_argument("--save_focus_vis", action="store_true", help="Pass --save_vis to 04_compute_focus_map.py")
    parser.add_argument(
        "--cpu_cores",
        type=int,
        default=8,
        help="Unified CPU worker budget for 02/04/05/06. The launcher uses this as the default sample-level parallelism across the whole pipeline.",
    )
    parser.add_argument(
        "--register_downsample_scale",
        type=float,
        default=0.5,
        help="Pass --downsample_scale to 02_register.py. Values like 0.5 can greatly speed up ECC on large images.",
    )
    parser.add_argument(
        "--register_warp_mode",
        type=str,
        default="euclidean",
        choices=REGISTER_WARP_CHOICES,
        help="Pass --warp_mode to 02_register.py.",
    )
    parser.add_argument(
        "--register_number_of_iterations",
        type=int,
        default=500,
        help="Pass --number_of_iterations to 02_register.py.",
    )
    parser.add_argument(
        "--register_termination_eps",
        type=float,
        default=1e-6,
        help="Pass --termination_eps to 02_register.py.",
    )
    parser.add_argument(
        "--register_gaussian_size",
        type=int,
        default=5,
        help="Pass --gaussian_size to 02_register.py.",
    )
    parser.add_argument(
        "--save_pseudo_gt_debug",
        action="store_true",
        help="Pass --save_artifact_masks to 06_build_pseudo_gt.py",
    )
    parser.add_argument(
        "--export_run_quality_checks",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Pass --run_quality_checks/--no-run_quality_checks to 06_build_pseudo_gt.py",
    )
    parser.add_argument(
        "--export_simple_mode",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pass --simple_mode/--no-simple_mode to 06_build_pseudo_gt.py",
    )
    parser.add_argument(
        "--export_evaluation_mode",
        type=str,
        default="simple",
        choices=["simple", "full"],
        help="Pass --evaluation_mode to 06_build_pseudo_gt.py",
    )
    return parser


def build_command(py_exe: str, script: Path, extra: List[str]) -> List[str]:
    return [py_exe, str(script), *extra]


def run_step(name: str, cmd: List[str], cwd: Path) -> None:
    print(f"\n[STEP] {name}")
    print("[CMD] ", " ".join(cmd))
    result = subprocess.run(cmd, cwd=str(cwd))
    if result.returncode != 0:
        raise SystemExit(f"\n[ERROR] Step failed: {name} (exit code={result.returncode})")
    print(f"[DONE] {name}")


def chunked(items: list[str], batch_size: int) -> Iterable[list[str]]:
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]


def append_flag(items: List[str], enabled: bool, flag: str) -> None:
    if enabled:
        items.append(flag)


def append_optional_filter(items: List[str], flag: str, value: str | Path | None) -> None:
    if value is not None:
        items += [flag, str(value)]


def build_filter_args(
    args: argparse.Namespace,
    *,
    include_sample_id: bool = False,
    sample_ids_file: Path | None = None,
) -> List[str]:
    items = ["--dataset_name", args.dataset_name]
    append_optional_filter(items, "--subset_name", args.subset_name)
    append_optional_filter(items, "--region_id", args.region_id)
    if include_sample_id:
        append_optional_filter(items, "--sample_id", args.sample_id)
    append_optional_filter(items, "--sample_ids_file", sample_ids_file)
    return items


def build_scan_args(args: argparse.Namespace) -> List[str]:
    return [*build_filter_args(args), "--incremental"]


def build_parallel_config(args: argparse.Namespace) -> dict[str, int]:
    cpu_cores = max(1, int(args.cpu_cores))
    return {
        "cpu_cores": cpu_cores,
        "register_sample_workers": cpu_cores,
        "register_num_workers": 1,
        "focus_sample_workers": cpu_cores,
        "focus_image_workers": 1,
        "fusion_sample_workers": cpu_cores,
        "export_sample_workers": cpu_cores,
    }


def build_register_args(args: argparse.Namespace, filter_args: List[str], parallel: dict[str, int]) -> List[str]:
    items = [*filter_args]
    append_flag(items, args.overwrite, "--overwrite")
    append_flag(items, args.save_register_meta, "--save_meta")
    items += [
        "--sample_workers", str(parallel["register_sample_workers"]),
        "--num_workers", str(parallel["register_num_workers"]),
        "--downsample_scale", str(args.register_downsample_scale),
        "--warp_mode", args.register_warp_mode,
        "--number_of_iterations", str(args.register_number_of_iterations),
        "--termination_eps", str(args.register_termination_eps),
        "--gaussian_size", str(args.register_gaussian_size),
    ]
    return items


def build_crop_args(args: argparse.Namespace, filter_args: List[str]) -> List[str]:
    items = [*filter_args]
    append_flag(items, args.overwrite, "--overwrite")
    return items


def build_focus_args(args: argparse.Namespace, filter_args: List[str], parallel: dict[str, int]) -> List[str]:
    items = [*filter_args, "--focus_method", args.focus_method]
    append_flag(items, args.overwrite, "--overwrite")
    append_flag(items, args.save_focus_vis, "--save_vis")
    items += [
        "--sample_workers", str(parallel["focus_sample_workers"]),
        "--image_workers", str(parallel["focus_image_workers"]),
    ]
    return items


def build_fusion_args(args: argparse.Namespace, filter_args: List[str], parallel: dict[str, int]) -> List[str]:
    items = [*filter_args]
    append_flag(items, args.overwrite, "--overwrite")
    items += ["--sample_workers", str(parallel["fusion_sample_workers"])]
    return items


def build_export_args(
    args: argparse.Namespace,
    filter_args: List[str],
    parallel: dict[str, int],
) -> List[str]:
    items = [*filter_args]
    append_flag(items, args.overwrite, "--overwrite")
    append_flag(items, args.save_pseudo_gt_debug, "--save_artifact_masks")
    items += ["--sample_workers", str(parallel["export_sample_workers"])]
    items.append("--run_quality_checks" if args.export_run_quality_checks else "--no-run_quality_checks")
    if args.export_run_quality_checks:
        items.append("--simple_mode" if args.export_simple_mode else "--no-simple_mode")
        items += ["--evaluation_mode", args.export_evaluation_mode]
    return items


def build_pipeline_steps(
    args: argparse.Namespace,
    scripts_dir: Path,
    py_exe: str,
    filter_args: List[str],
    parallel: dict[str, int],
) -> List[tuple[str, List[str]]]:
    return [
        (
            "02_register",
            build_command(
                py_exe,
                scripts_dir / STEP_SCRIPT_NAMES["register"],
                build_register_args(args, filter_args, parallel),
            ),
        ),
        (
            "03_crop_registered_stack",
            build_command(
                py_exe,
                scripts_dir / STEP_SCRIPT_NAMES["crop"],
                build_crop_args(args, filter_args),
            ),
        ),
        (
            "04_compute_focus_map",
            build_command(
                py_exe,
                scripts_dir / STEP_SCRIPT_NAMES["focus"],
                build_focus_args(args, filter_args, parallel),
            ),
        ),
        (
            "05_run_fusion",
            build_command(
                py_exe,
                scripts_dir / STEP_SCRIPT_NAMES["fusion"],
                build_fusion_args(args, filter_args, parallel),
            ),
        ),
        (
            "06_build_pseudo_gt",
            build_command(
                py_exe,
                scripts_dir / STEP_SCRIPT_NAMES["export"],
                build_export_args(args, filter_args, parallel),
            ),
        ),
    ]


def write_batch_sample_ids(reports_dir: Path, batch_idx: int, sample_ids: list[str]) -> Path:
    batch_dir = reports_dir / "_batch_runs"
    batch_dir.mkdir(parents=True, exist_ok=True)
    sample_ids_file = batch_dir / f"batch_{batch_idx:04d}_sample_ids.txt"
    sample_ids_file.write_text("\n".join(sample_ids) + "\n", encoding="utf-8")
    return sample_ids_file


def remove_file_quietly(path: Path, stop_at: Path | None = None) -> None:
    try:
        if path.exists():
            path.unlink()
            if stop_at is not None:
                prune_empty_parents(path.parent, stop_at)
    except Exception:
        pass


def select_target_sample_ids(args: argparse.Namespace, reports_dir: Path) -> list[str]:
    manifest_csv = reports_dir / "dataset_manifest.csv"
    rows = load_manifest_rows(manifest_csv)
    filtered = filter_rows(
        rows,
        dataset_name=args.dataset_name,
        subset_name=args.subset_name,
        region_id=args.region_id,
        sample_id=args.sample_id,
    )
    if args.overwrite:
        return [row["sample_id"] for row in filtered]

    selected = [
        row
        for row in filtered
        if row.get("export_status") != "done" and row.get("register_status") != "dropped"
    ]
    return [row["sample_id"] for row in selected]


def print_launch_summary(args: argparse.Namespace, py_exe: str, misr_root: Path) -> None:
    parallel = build_parallel_config(args)
    print("=" * 70)
    print("MISR pipeline launcher")
    print(f"Python      : {py_exe}")
    print(f"MISR root   : {misr_root}")
    print(f"Dataset     : {args.dataset_name}")
    print(f"Subset      : {args.subset_name if args.subset_name else '*'}")
    print(f"Region      : {args.region_id if args.region_id else '*'}")
    print(f"Sample      : {args.sample_id if args.sample_id else '*'}")
    print(f"Batch size  : {args.batch_size}")
    print(f"CPU cores   : {parallel['cpu_cores']}")
    print(
        "Workers     : "
        f"02={parallel['register_sample_workers']}x{parallel['register_num_workers']}, "
        f"04={parallel['focus_sample_workers']}x{parallel['focus_image_workers']}, "
        f"05={parallel['fusion_sample_workers']}, "
        f"06={parallel['export_sample_workers']}"
    )
    print(f"Reg config  : mode={args.register_warp_mode}, scale={args.register_downsample_scale}, iters={args.register_number_of_iterations}")
    print(
        "Export cfg  : "
        f"run_quality_checks={args.export_run_quality_checks}, "
        f"simple_mode={args.export_simple_mode}, "
        f"evaluation_mode={args.export_evaluation_mode}"
    )
    print("=" * 70)


def run_pipeline_steps(steps: List[tuple[str, List[str]]], cwd: Path, *, step_suffix: str = "") -> None:
    for name, cmd in steps:
        display_name = f"{name}{step_suffix}" if step_suffix else name
        run_step(display_name, cmd, cwd=cwd)


def cleanup_sample_intermediates(row: dict) -> None:
    cropped_dir = get_cropped_output_dir(
        PROJECT_ROOT,
        row["dataset_name"],
        row["subset_name"],
        row["region_id"],
    )
    if cropped_dir.exists():
        shutil.rmtree(cropped_dir)
        prune_empty_parents(cropped_dir.parent, MISR_ROOT / "outputs" / "cropped")

    decision_dir = get_decision_map_output_dir(
        PROJECT_ROOT,
        row["dataset_name"],
        row["subset_name"],
        row["region_id"],
    )
    if decision_dir.exists():
        shutil.rmtree(decision_dir)
        prune_empty_parents(decision_dir.parent, MISR_ROOT / "outputs" / "decision_maps")

    fused_dir = get_fused_output_dir(
        PROJECT_ROOT,
        FUSION_METHOD,
        row["dataset_name"],
        row["subset_name"],
        row["region_id"],
    )
    if fused_dir.exists():
        shutil.rmtree(fused_dir)
        prune_empty_parents(fused_dir.parent, MISR_ROOT / "outputs" / "fused")


def cleanup_scope_outputs(args: argparse.Namespace, *, sample_ids: list[str] | None = None) -> None:
    manifest_csv = get_reports_dir(PROJECT_ROOT) / "dataset_manifest.csv"
    rows = load_manifest_rows(manifest_csv)
    filtered = filter_rows(
        rows,
        dataset_name=args.dataset_name,
        subset_name=args.subset_name,
        region_id=args.region_id,
        sample_id=args.sample_id,
        sample_ids=sample_ids,
    )
    for row in filtered:
        cleanup_sample_intermediates(row)


def run_single_scope(args: argparse.Namespace, scripts_dir: Path, py_exe: str, cwd: Path) -> None:
    parallel = build_parallel_config(args)
    filter_args = build_filter_args(args, include_sample_id=True)
    steps = build_pipeline_steps(
        args,
        scripts_dir,
        py_exe,
        filter_args,
        parallel,
    )
    run_pipeline_steps(steps, cwd)
    if args.cleanup_temp:
        cleanup_scope_outputs(args)
    print("\n[ALL DONE] 01~06 pipeline finished successfully.")


def run_batched_scope(
    args: argparse.Namespace,
    scripts_dir: Path,
    py_exe: str,
    cwd: Path,
    reports_dir: Path,
) -> None:
    parallel = build_parallel_config(args)
    sample_ids = select_target_sample_ids(args, reports_dir)
    if not sample_ids:
        print("[INFO] No matched samples require processing.")
        return

    total_batches = (len(sample_ids) + args.batch_size - 1) // args.batch_size
    print(f"[INFO] Batched mode enabled: total_samples={len(sample_ids)}, total_batches={total_batches}")
    print("[INFO] Each batch will run 02~06 to completion, then clean intermediate outputs before the next batch.")

    for batch_idx, batch_sample_ids in enumerate(chunked(sample_ids, args.batch_size), start=1):
        sample_ids_file = write_batch_sample_ids(reports_dir, batch_idx, batch_sample_ids)
        print("\n" + "-" * 70)
        print(f"[BATCH] {batch_idx}/{total_batches} | samples={len(batch_sample_ids)}")
        print(f"[BATCH] sample_ids_file={sample_ids_file}")
        print("-" * 70)

        filter_args = build_filter_args(args, sample_ids_file=sample_ids_file)
        steps = build_pipeline_steps(
            args,
            scripts_dir,
            py_exe,
            filter_args,
            parallel,
        )

        try:
            run_pipeline_steps(steps, cwd, step_suffix=f" [batch {batch_idx}/{total_batches}]")
            cleanup_scope_outputs(args, sample_ids=batch_sample_ids)
        finally:
            remove_file_quietly(sample_ids_file, reports_dir)

    print("\n[ALL DONE] Batched 02~06 pipeline finished successfully.")


def main() -> None:
    args = build_parser().parse_args()

    scripts_dir = CURRENT_DIR
    py_exe = sys.executable
    reports_dir = get_reports_dir(PROJECT_ROOT)
    reports_dir.mkdir(parents=True, exist_ok=True)

    print_launch_summary(args, py_exe, MISR_ROOT)

    if not args.skip_scan:
        run_step(
            "01_scan_dataset",
            build_command(py_exe, scripts_dir / STEP_SCRIPT_NAMES["scan"], build_scan_args(args)),
            cwd=PROJECT_ROOT,
        )

    use_batch_mode = args.sample_id is None and args.batch_size > 0
    if use_batch_mode:
        run_batched_scope(args, scripts_dir, py_exe, PROJECT_ROOT, reports_dir)
    else:
        run_single_scope(args, scripts_dir, py_exe, PROJECT_ROOT)


if __name__ == "__main__":
    main()
