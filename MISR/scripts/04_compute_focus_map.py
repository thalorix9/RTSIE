from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

CURRENT_DIR = Path(__file__).resolve().parent
MISR_ROOT = CURRENT_DIR.parent
PROJECT_ROOT = MISR_ROOT.parent
sys.path.append(str(MISR_ROOT / "src"))

from focus.decision_map import decision_map_to_vis, weak_smooth_low_confidence_regions
from focus.laplacian import laplacian_map
from focus.mixed_focus import (
    mix_normalized_focus_maps,
    mixed_ten_lap_components,
    normalize_focus_map_with_bounds,
)
from focus.ridge_hessian import ridge_hessian_map
from focus.tenengrad import normalize_to_uint8, tenengrad_map
from utils.path_manager import get_decision_map_output_dir, get_effective_stack_dir, get_reports_dir
from utils.pipeline_common import (
    filter_rows,
    list_stack_images,
    load_sample_ids_file,
    load_manifest_rows,
    now_str,
    read_gray_image,
    resolve_process_workers,
    save_manifest_rows,
)


def percentile_normalize(gray: np.ndarray, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    gray = np.asarray(gray, dtype=np.float32)
    lo = float(np.percentile(gray, low))
    hi = float(np.percentile(gray, high))
    if hi - lo < 1e-8:
        return np.zeros_like(gray, dtype=np.uint8)
    gray = np.clip(gray, lo, hi)
    gray = (gray - lo) / (hi - lo)
    return np.clip(gray * 255.0, 0, 255).astype(np.uint8)


def clahe_enhance(gray: np.ndarray, clip_limit: float = 2.0, tile_grid_size: int = 8) -> np.ndarray:
    gray = np.asarray(gray, dtype=np.uint8)
    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=(tile_grid_size, tile_grid_size),
    )
    return clahe.apply(gray)


def normalize_for_focus(
    gray: np.ndarray,
    use_clahe: bool = False,
    low: float = 1.0,
    high: float = 99.0,
) -> np.ndarray:
    normalized = percentile_normalize(gray, low=low, high=high)
    if use_clahe:
        normalized = clahe_enhance(normalized)
    return normalized


FOCUS_PARAMS = {
    "tenengrad": {"ksize": 3, "smooth_ksize": 5},
    "laplacian": {"ksize": 3, "smooth_ksize": 5, "use_abs": True, "square_response": False},
    "mixed_ten_lap": {
        "ten_ksize": 3,
        "ten_smooth_ksize": 5,
        "lap_ksize": 3,
        "lap_smooth_ksize": 5,
        "lap_use_abs": True,
        "lap_square_response": False,
        "alpha": 0.7,
        "beta": 0.3,
        "norm_method": "minmax",
        "final_smooth_ksize": 0,
    },
    "ridge_hessian": {
        "sigmas": (1.0, 2.0, 3.0),
        "beta": 0.45,
        "smooth_ksize": 3,
    },
    "mixed_ten_lap_ridge": {
        "ten_ksize": 3,
        "ten_smooth_ksize": 5,
        "lap_ksize": 3,
        "lap_smooth_ksize": 5,
        "lap_use_abs": True,
        "lap_square_response": False,
        "ridge_sigmas": (1.0, 2.0, 3.0),
        "ridge_beta": 0.45,
        "ridge_smooth_ksize": 3,
        "alpha": 0.5,
        "beta": 0.2,
        "gamma": 0.3,
        "final_smooth_ksize": 0,
    },
}

LOW_CONFIDENCE_PERCENTILE = 30.0
LOW_CONFIDENCE_MEDIAN_KSIZE = 3
STACKWISE_FOCUS_METHODS = {"mixed_ten_lap", "ridge_hessian", "mixed_ten_lap_ridge"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute decision/confidence maps from cropped stack outputs with classical focus measures."
    )
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--subset_name", type=str, default=None)
    parser.add_argument("--region_id", type=str, default=None)
    parser.add_argument("--sample_id", type=str, default=None)
    parser.add_argument("--sample_ids_file", type=str, default=None, help="Text file with one sample_id per line.")
    parser.add_argument(
        "--focus_method",
        type=str,
        default="mixed_ten_lap",
        choices=["tenengrad", "laplacian", "mixed_ten_lap", "ridge_hessian", "mixed_ten_lap_ridge"],
    )
    parser.add_argument("--low", type=float, default=1.0)
    parser.add_argument("--high", type=float, default=99.0)
    parser.add_argument("--use_clahe", action="store_true")
    parser.add_argument("--median_ksize", type=int, default=5)
    parser.add_argument("--morph_kernel_size", type=int, default=3)
    parser.add_argument("--save_vis", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--skip_done",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip samples with completed decision outputs.",
    )
    parser.add_argument("--flush_every", type=int, default=20)
    parser.add_argument("--sample_workers", type=int, default=0, help="Parallel workers across samples. 0 means auto.")
    parser.add_argument("--image_workers", type=int, default=0, help="Parallel workers within one sample. 0 means auto.")
    return parser.parse_args()


def update_status(
    row: dict,
    focus_status: str | None = None,
    decision_status: str | None = None,
    sample_status: str | None = None,
    error_msg: str = "",
) -> None:
    if focus_status is not None:
        row["focus_status"] = focus_status
    if decision_status is not None:
        row["decision_status"] = decision_status
    if sample_status is not None:
        row["sample_status"] = sample_status
    row["last_error"] = error_msg
    row["last_update_time"] = now_str()


def sanitize_float_map(
    x: np.ndarray,
    clip_min: float | None = None,
    clip_max: float | None = None,
) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if clip_min is not None or clip_max is not None:
        lo = clip_min if clip_min is not None else -np.inf
        hi = clip_max if clip_max is not None else np.inf
        arr = np.clip(arr, lo, hi)
    return arr.astype(np.float32)


def compute_focus_map(img: np.ndarray, focus_method: str) -> np.ndarray:
    if focus_method == "tenengrad":
        cfg = FOCUS_PARAMS["tenengrad"]
        return sanitize_float_map(
            tenengrad_map(img, ksize=cfg["ksize"], smooth_ksize=cfg["smooth_ksize"]),
            clip_min=0.0,
        )
    if focus_method == "laplacian":
        cfg = FOCUS_PARAMS["laplacian"]
        return sanitize_float_map(
            laplacian_map(
                img,
                ksize=cfg["ksize"],
                smooth_ksize=cfg["smooth_ksize"],
                use_abs=cfg["use_abs"],
                square_response=cfg["square_response"],
            ),
            clip_min=0.0,
        )
    raise ValueError(f"{focus_method} should be handled by the stack-aware pipeline")


def _compute_focus_map_item(
    idx: int,
    image_path: str,
    focus_method: str,
    low: float,
    high: float,
    use_clahe: bool,
) -> tuple[int, np.ndarray]:
    gray = read_gray_image(image_path)
    normalized = normalize_for_focus(gray, use_clahe=use_clahe, low=low, high=high)
    return idx, compute_focus_map(normalized, focus_method=focus_method)


def build_confidence_map(best_vals: np.ndarray, second_best: np.ndarray) -> np.ndarray:
    conf = np.asarray(best_vals, dtype=np.float32) - np.asarray(second_best, dtype=np.float32)
    return sanitize_float_map(conf, clip_min=0.0)


def update_best_focus_stats(
    idx: int,
    focus_map: np.ndarray,
    best_vals: np.ndarray | None,
    second_best: np.ndarray | None,
    best_idx: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fmap = np.asarray(focus_map, dtype=np.float32)
    if best_vals is None or second_best is None or best_idx is None:
        return (
            fmap.astype(np.float32, copy=True),
            np.zeros_like(fmap, dtype=np.float32),
            np.full(fmap.shape, int(idx), dtype=np.int32),
        )

    old_best = best_vals
    better = fmap > old_best
    second_best = np.where(better, old_best, np.maximum(second_best, fmap)).astype(np.float32)
    best_vals = np.where(better, fmap, old_best).astype(np.float32)
    best_idx = np.where(better, idx, best_idx).astype(np.int32)
    return best_vals, second_best, best_idx


def resolve_image_workers(requested: int, sample_workers: int) -> int:
    cpu_total = max(1, __import__("os").cpu_count() or 1)
    if requested > 0:
        return requested
    if sample_workers > 1:
        return 1
    return min(4, cpu_total)


def decision_output_complete(
    out_dir: Path,
    image_names: list[str],
    stack_dir: Path,
    worker_cfg: dict,
) -> bool:
    decision_pack = out_dir / "decision_pack.npz"
    meta_path = out_dir / "focus_meta.json"
    if not decision_pack.exists() or not meta_path.exists():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return False

    normalization = meta.get("normalization") or {}
    smoothing = meta.get("decision_map_smoothing") or {}
    execution = meta.get("execution") or {}

    if meta.get("focus_method") != worker_cfg["focus_method"]:
        return False
    if list(meta.get("image_names") or []) != list(image_names):
        return False
    if str(meta.get("image_source_dir") or "") != str(stack_dir):
        return False
    if worker_cfg["focus_method"] in STACKWISE_FOCUS_METHODS:
        if normalization.get("method") != "stackwise_percentile_bounds":
            return False
        input_norm = normalization.get("input_normalization") or {}
        if float(input_norm.get("low", -1.0)) != float(worker_cfg["low"]):
            return False
        if float(input_norm.get("high", -1.0)) != float(worker_cfg["high"]):
            return False
        if bool(input_norm.get("use_clahe")) != bool(worker_cfg["use_clahe"]):
            return False
        component_weights = normalization.get("component_weights") or {}
        if worker_cfg["focus_method"] == "ridge_hessian":
            if "ridge_hessian" not in component_weights:
                return False
        elif worker_cfg["focus_method"] == "mixed_ten_lap":
            if "tenengrad" not in component_weights or "laplacian" not in component_weights:
                return False
        else:
            if not {"tenengrad", "laplacian", "ridge_hessian"}.issubset(component_weights.keys()):
                return False
    else:
        if normalization.get("method") != "percentile_minmax":
            return False
        if float(normalization.get("low", -1.0)) != float(worker_cfg["low"]):
            return False
        if float(normalization.get("high", -1.0)) != float(worker_cfg["high"]):
            return False
        if bool(normalization.get("use_clahe")) != bool(worker_cfg["use_clahe"]):
            return False
    if smoothing.get("mode") != "confidence_guided_weak_smoothing":
        return False
    if int(smoothing.get("median_ksize", -1)) != int(LOW_CONFIDENCE_MEDIAN_KSIZE):
        return False
    if int(smoothing.get("morph_kernel_size", -1)) != int(worker_cfg["morph_kernel_size"]):
        return False
    if execution.get("image_read_mode") != "grayscale":
        return False
    if execution.get("aggregation_mode") != "online_best_second_best":
        return False
    if worker_cfg["focus_method"] in STACKWISE_FOCUS_METHODS:
        if execution.get("focus_pipeline") != "stackwise_component_mix":
            return False
    return True


def iter_focus_results(image_paths: list[Path], worker_cfg: dict):
    if worker_cfg["image_workers"] > 1 and len(image_paths) > 1:
        with ThreadPoolExecutor(max_workers=worker_cfg["image_workers"]) as executor:
            futures = [
                executor.submit(
                    _compute_focus_map_item,
                    idx,
                    str(path),
                    worker_cfg["focus_method"],
                    worker_cfg["low"],
                    worker_cfg["high"],
                    worker_cfg["use_clahe"],
                )
                for idx, path in enumerate(image_paths)
            ]
            for future in as_completed(futures):
                yield future.result()
    else:
        for idx, path in enumerate(image_paths):
            yield _compute_focus_map_item(
                idx,
                str(path),
                worker_cfg["focus_method"],
                worker_cfg["low"],
                worker_cfg["high"],
                worker_cfg["use_clahe"],
            )


def _sample_response_values(response_map: np.ndarray, stride: int = 16) -> np.ndarray:
    sampled = np.asarray(response_map[::stride, ::stride], dtype=np.float32).reshape(-1)
    return sampled[np.isfinite(sampled)]


def _compute_stackwise_components_item(
    idx: int,
    image_path: str,
    worker_cfg: dict,
) -> tuple[int, dict[str, np.ndarray]]:
    gray = read_gray_image(image_path)
    normalized = normalize_for_focus(
        gray,
        use_clahe=worker_cfg["use_clahe"],
        low=worker_cfg["low"],
        high=worker_cfg["high"],
    )
    method = worker_cfg["focus_method"]
    if method == "mixed_ten_lap":
        cfg = FOCUS_PARAMS["mixed_ten_lap"]
        ten_map, lap_map = mixed_ten_lap_components(
            normalized,
            ten_ksize=cfg["ten_ksize"],
            ten_smooth_ksize=cfg["ten_smooth_ksize"],
            lap_ksize=cfg["lap_ksize"],
            lap_smooth_ksize=cfg["lap_smooth_ksize"],
            lap_use_abs=cfg["lap_use_abs"],
            lap_square_response=cfg["lap_square_response"],
        )
        return idx, {
            "tenengrad": sanitize_float_map(ten_map, clip_min=0.0),
            "laplacian": sanitize_float_map(lap_map, clip_min=0.0),
        }
    if method == "ridge_hessian":
        cfg = FOCUS_PARAMS["ridge_hessian"]
        ridge_map = ridge_hessian_map(
            normalized,
            sigmas=cfg["sigmas"],
            beta=cfg["beta"],
            smooth_ksize=cfg["smooth_ksize"],
        )
        return idx, {"ridge_hessian": sanitize_float_map(ridge_map, clip_min=0.0)}

    cfg = FOCUS_PARAMS["mixed_ten_lap_ridge"]
    ten_map, lap_map = mixed_ten_lap_components(
        normalized,
        ten_ksize=cfg["ten_ksize"],
        ten_smooth_ksize=cfg["ten_smooth_ksize"],
        lap_ksize=cfg["lap_ksize"],
        lap_smooth_ksize=cfg["lap_smooth_ksize"],
        lap_use_abs=cfg["lap_use_abs"],
        lap_square_response=cfg["lap_square_response"],
    )
    ridge_map = ridge_hessian_map(
        normalized,
        sigmas=cfg["ridge_sigmas"],
        beta=cfg["ridge_beta"],
        smooth_ksize=cfg["ridge_smooth_ksize"],
    )
    return idx, {
        "tenengrad": sanitize_float_map(ten_map, clip_min=0.0),
        "laplacian": sanitize_float_map(lap_map, clip_min=0.0),
        "ridge_hessian": sanitize_float_map(ridge_map, clip_min=0.0),
    }


def iter_stackwise_component_results(image_paths: list[Path], worker_cfg: dict):
    if worker_cfg["image_workers"] > 1 and len(image_paths) > 1:
        with ThreadPoolExecutor(max_workers=worker_cfg["image_workers"]) as executor:
            futures = [
                executor.submit(_compute_stackwise_components_item, idx, str(path), worker_cfg)
                for idx, path in enumerate(image_paths)
            ]
            for future in as_completed(futures):
                yield future.result()
    else:
        for idx, path in enumerate(image_paths):
            yield _compute_stackwise_components_item(idx, str(path), worker_cfg)


def resolve_stack_normalization_bounds(samples: list[np.ndarray]) -> tuple[float, float]:
    valid_samples = [x for x in samples if x.size > 0]
    if not valid_samples:
        return 0.0, 1.0
    merged = np.concatenate(valid_samples, axis=0).astype(np.float32, copy=False)
    low = float(np.percentile(merged, 1.0))
    high = float(np.percentile(merged, 99.5))
    if high <= low + 1e-8:
        high = low + 1.0
    return low, high


def process_stackwise_focus_sample(
    image_paths: list[Path],
    worker_cfg: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    component_maps: dict[str, dict[int, np.ndarray]] = {}
    component_samples: dict[str, list[np.ndarray]] = {}

    for idx, component_dict in iter_stackwise_component_results(image_paths, worker_cfg):
        for name, response_map in component_dict.items():
            component_maps.setdefault(name, {})[idx] = response_map
            component_samples.setdefault(name, []).append(_sample_response_values(response_map))

    component_bounds: dict[str, tuple[float, float]] = {
        name: resolve_stack_normalization_bounds(samples)
        for name, samples in component_samples.items()
    }

    method = worker_cfg["focus_method"]
    if method == "mixed_ten_lap":
        cfg = FOCUS_PARAMS["mixed_ten_lap"]
        weights = {
            "tenengrad": float(cfg["alpha"]),
            "laplacian": float(cfg["beta"]),
        }
        final_smooth_ksize = int(cfg["final_smooth_ksize"])
    elif method == "ridge_hessian":
        weights = {"ridge_hessian": 1.0}
        final_smooth_ksize = 0
    else:
        cfg = FOCUS_PARAMS["mixed_ten_lap_ridge"]
        weights = {
            "tenengrad": float(cfg["alpha"]),
            "laplacian": float(cfg["beta"]),
            "ridge_hessian": float(cfg["gamma"]),
        }
        final_smooth_ksize = int(cfg["final_smooth_ksize"])

    best_vals: np.ndarray | None = None
    second_best: np.ndarray | None = None
    best_idx: np.ndarray | None = None

    for idx in range(len(image_paths)):
        normalized_components: dict[str, np.ndarray] = {}
        for name, weight in weights.items():
            if weight <= 0:
                continue
            low, high = component_bounds[name]
            normalized_components[name] = normalize_focus_map_with_bounds(
                component_maps[name][idx],
                low=low,
                high=high,
            )

        if method == "mixed_ten_lap":
            mixed_map = mix_normalized_focus_maps(
                fmap_ten=normalized_components["tenengrad"],
                fmap_lap=normalized_components["laplacian"],
                alpha=weights["tenengrad"],
                beta=weights["laplacian"],
                final_smooth_ksize=final_smooth_ksize,
            )
        elif method == "ridge_hessian":
            mixed_map = normalized_components["ridge_hessian"].astype(np.float32, copy=True)
        else:
            weight_sum = sum(weights.values())
            mixed_map = (
                weights["tenengrad"] * normalized_components["tenengrad"]
                + weights["laplacian"] * normalized_components["laplacian"]
                + weights["ridge_hessian"] * normalized_components["ridge_hessian"]
            ) / max(weight_sum, 1e-8)
            mixed_map = mixed_map.astype(np.float32)
            if final_smooth_ksize and final_smooth_ksize > 1:
                mixed_map = cv2.GaussianBlur(
                    mixed_map,
                    (final_smooth_ksize, final_smooth_ksize),
                    0,
                )

        best_vals, second_best, best_idx = update_best_focus_stats(
            idx=idx,
            focus_map=sanitize_float_map(mixed_map, clip_min=0.0),
            best_vals=best_vals,
            second_best=second_best,
            best_idx=best_idx,
        )

    if best_vals is None or second_best is None or best_idx is None:
        raise ValueError(f"failed to compute {method} focus maps")

    normalization_meta: dict[str, object] = {
        "method": "stackwise_percentile_bounds",
        "input_normalization": {
            "method": "percentile_minmax",
            "low": worker_cfg["low"],
            "high": worker_cfg["high"],
            "use_clahe": worker_cfg["use_clahe"],
        },
        "component_bounds": {
            name: {"low": bounds[0], "high": bounds[1]}
            for name, bounds in component_bounds.items()
        },
        "component_weights": weights,
        "sampling_stride": 16,
    }
    return best_vals, second_best, best_idx, normalization_meta


def process_one_sample(row: dict, worker_cfg: dict) -> dict:
    cv2.setNumThreads(1)
    sample_id = row["sample_id"]
    stack_dir = get_effective_stack_dir(
        PROJECT_ROOT,
        row["dataset_name"],
        row["subset_name"],
        row["region_id"],
        fallback_ml_dir=row["ml_dir"],
    )
    image_paths = list_stack_images(stack_dir)
    if len(image_paths) < 2:
        raise ValueError("less than 2 valid stack images")

    if worker_cfg["focus_method"] in STACKWISE_FOCUS_METHODS:
        best_vals, second_best, best_idx, normalization_meta = process_stackwise_focus_sample(
            image_paths=image_paths,
            worker_cfg=worker_cfg,
        )
    else:
        best_vals = None
        second_best = None
        best_idx = None
        for idx, focus_map in iter_focus_results(image_paths, worker_cfg):
            best_vals, second_best, best_idx = update_best_focus_stats(
                idx=idx,
                focus_map=focus_map,
                best_vals=best_vals,
                second_best=second_best,
                best_idx=best_idx,
            )

        if best_vals is None or second_best is None or best_idx is None:
            raise ValueError("failed to compute focus maps")
        normalization_meta = {
            "method": "percentile_minmax",
            "low": worker_cfg["low"],
            "high": worker_cfg["high"],
            "use_clahe": worker_cfg["use_clahe"],
        }

    confidence_map = build_confidence_map(best_vals, second_best)
    decision_map, low_conf_threshold, low_conf_ratio = weak_smooth_low_confidence_regions(
        best_idx,
        confidence_map=confidence_map,
        low_conf_percentile=LOW_CONFIDENCE_PERCENTILE,
        median_ksize=LOW_CONFIDENCE_MEDIAN_KSIZE,
        morph_kernel_size=worker_cfg["morph_kernel_size"],
    )

    decision_out_dir = get_decision_map_output_dir(
        PROJECT_ROOT,
        row["dataset_name"],
        row["subset_name"],
        row["region_id"],
    )
    decision_out_dir.mkdir(parents=True, exist_ok=True)

    num_levels = len(image_paths)
    decision_dtype = np.uint8 if num_levels <= 255 else (np.uint16 if num_levels <= 65535 else np.uint32)
    np.savez_compressed(
        decision_out_dir / "decision_pack.npz",
        decision_map=decision_map.astype(decision_dtype),
        confidence_map=confidence_map.astype(np.float32),
    )

    if worker_cfg["save_vis"]:
        decision_vis = decision_map_to_vis(decision_map, num_levels=num_levels)
        confidence_vis = normalize_to_uint8(confidence_map)
        cv2.imwrite(str(decision_out_dir / "decision_map_vis.png"), decision_vis)
        cv2.imwrite(str(decision_out_dir / "confidence_map_vis.png"), confidence_vis)

    meta = {
        "sample_id": sample_id,
        "num_images": num_levels,
        "image_names": [p.name for p in image_paths],
        "image_source_dir": str(stack_dir),
        "focus_method": worker_cfg["focus_method"],
        "focus_params": FOCUS_PARAMS[worker_cfg["focus_method"]],
        "normalization": normalization_meta,
        "decision_map_smoothing": {
            "mode": "confidence_guided_weak_smoothing",
            "low_confidence_percentile": LOW_CONFIDENCE_PERCENTILE,
            "low_confidence_threshold": low_conf_threshold,
            "low_confidence_ratio": low_conf_ratio,
            "median_ksize": LOW_CONFIDENCE_MEDIAN_KSIZE,
            "morph_kernel_size": worker_cfg["morph_kernel_size"],
        },
        "parallel": {
            "sample_workers": worker_cfg["sample_workers"],
            "image_workers": worker_cfg["image_workers"],
        },
        "execution": {
            "image_read_mode": "grayscale",
            "normalization_mode": "per_image_percentile_then_optional_clahe",
            "aggregation_mode": "online_best_second_best",
            "focus_pipeline": (
                "stackwise_component_mix"
                if worker_cfg["focus_method"] in STACKWISE_FOCUS_METHODS
                else "single_measure_online"
            ),
        },
        "confidence_dtype": "float32",
        "confidence_nonnegative": True,
        "confidence_definition": "best_focus_response_minus_second_best_focus_response",
    }
    with open(decision_out_dir / "focus_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    return {
        "sample_id": sample_id,
        "focus_status": "done",
        "decision_status": "done",
        "sample_status": "decision_ready",
        "error_msg": "",
        "message": (
            f"[OK] {sample_id}: focus_method={worker_cfg['focus_method']}, "
            f"images={num_levels}, image_workers={worker_cfg['image_workers']}"
        ),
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
    pending_rows: list[tuple[dict, dict]] = []

    for row in target_rows:
        total += 1
        sample_id = row["sample_id"]

        if row.get("crop_status") != "done":
            msg = f"crop_status={row.get('crop_status', '')}, skip focus"
            update_status(row, focus_status="skipped", decision_status="skipped", error_msg=msg)
            print(f"[SKIP] {sample_id}: {msg}")
            skip_count += 1
            processed_since_flush += 1
            if processed_since_flush >= args.flush_every:
                save_manifest_rows(manifest_csv, rows)
                processed_since_flush = 0
            continue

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
            update_status(row, focus_status="skipped", decision_status="skipped", error_msg=msg)
            print(f"[SKIP] {sample_id}: {msg}")
            skip_count += 1
            processed_since_flush += 1
            if processed_since_flush >= args.flush_every:
                save_manifest_rows(manifest_csv, rows)
                processed_since_flush = 0
            continue

        worker_cfg = {
            "focus_method": args.focus_method,
            "low": float(args.low),
            "high": float(args.high),
            "use_clahe": bool(args.use_clahe),
            "median_ksize": int(args.median_ksize),
            "morph_kernel_size": int(args.morph_kernel_size),
            "save_vis": bool(args.save_vis),
            "sample_workers": int(args.sample_workers),
            "image_workers": int(args.image_workers),
        }
        decision_out_dir = get_decision_map_output_dir(
            PROJECT_ROOT,
            row["dataset_name"],
            row["subset_name"],
            row["region_id"],
        )
        decision_out_dir.mkdir(parents=True, exist_ok=True)
        if args.skip_done and not args.overwrite:
            if (
                row.get("focus_status") == "done"
                and row.get("decision_status") == "done"
                and decision_output_complete(
                    decision_out_dir,
                    image_names=[p.name for p in image_paths],
                    stack_dir=stack_dir,
                    worker_cfg=worker_cfg,
                )
            ):
                print(f"[SKIP] {sample_id}: decision already done")
                skip_count += 1
                processed_since_flush += 1
                if processed_since_flush >= args.flush_every:
                    save_manifest_rows(manifest_csv, rows)
                    processed_since_flush = 0
                continue
        pending_rows.append((row, worker_cfg))

    if not pending_rows:
        save_manifest_rows(manifest_csv, rows)
        print("\n[SUMMARY]")
        print(f"Matched : {len(target_rows)}")
        print(f"Visited : {total}")
        print(f"OK      : {ok_count}")
        print(f"Skip    : {skip_count}")
        print(f"Error   : {error_count}")
        return

    sample_workers = resolve_process_workers(int(args.sample_workers), len(pending_rows), cap=8)
    resolved_image_workers = resolve_image_workers(int(args.image_workers), sample_workers)
    for _, worker_cfg in pending_rows:
        worker_cfg["sample_workers"] = sample_workers
        worker_cfg["image_workers"] = resolved_image_workers

    print(
        f"[INFO] Parallel config (04_compute_focus_map): "
        f"sample_workers={sample_workers}, image_workers={resolved_image_workers}"
    )
    if sample_workers <= 1:
        for row, worker_cfg in pending_rows:
            try:
                result = process_one_sample(row, worker_cfg)
                update_status(
                    row,
                    focus_status=result["focus_status"],
                    decision_status=result["decision_status"],
                    sample_status=result["sample_status"],
                    error_msg=result["error_msg"],
                )
                print(result["message"])
                ok_count += 1
            except Exception as e:
                update_status(row, focus_status="error", decision_status="error", sample_status="error", error_msg=str(e))
                print(f"[ERROR] {row['sample_id']}: {e}")
                error_count += 1
            processed_since_flush += 1
            if processed_since_flush >= args.flush_every:
                save_manifest_rows(manifest_csv, rows)
                processed_since_flush = 0
    else:
        with ProcessPoolExecutor(max_workers=sample_workers) as executor:
            future_map = {executor.submit(process_one_sample, dict(row), dict(cfg)): row for row, cfg in pending_rows}
            for future in as_completed(future_map):
                row = future_map[future]
                try:
                    result = future.result()
                    update_status(
                        row,
                        focus_status=result["focus_status"],
                        decision_status=result["decision_status"],
                        sample_status=result["sample_status"],
                        error_msg=result["error_msg"],
                    )
                    print(result["message"])
                    ok_count += 1
                except Exception as e:
                    update_status(row, focus_status="error", decision_status="error", sample_status="error", error_msg=str(e))
                    print(f"[ERROR] {row['sample_id']}: {e}")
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
    print(f"Skip    : {skip_count}")
    print(f"Error   : {error_count}")


if __name__ == "__main__":
    main()
