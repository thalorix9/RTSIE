from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import os
import time

import cv2
import numpy as np


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


@dataclass
class RegisterResult:
    """Result of registering one image to the reference slice."""

    image_name: str
    success: bool
    cc: float
    warp_mode: str
    message: str
    attempt_name: str = ""
    iterations: int = 0


@dataclass
class AdaptiveRegisterConfig:
    """One ECC attempt configuration used by the adaptive fallback strategy."""

    warp_mode: str
    number_of_iterations: int
    termination_eps: float
    gaussian_size: int
    cc_accept: float
    name: str


@dataclass
class LoadedImage:
    path: Path
    color: np.ndarray
    gray: np.ndarray


@dataclass
class RegisterStackProfile:
    num_images: int
    resolved_num_workers: int
    load_stack_seconds: float
    reference_selection_seconds: float
    shape_align_seconds: float
    register_seconds: float
    total_seconds: float


def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    return sorted(
        [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    )


def read_image(path: str | Path, as_gray: bool = False) -> np.ndarray:
    path = str(path)
    flag = cv2.IMREAD_GRAYSCALE if as_gray else cv2.IMREAD_COLOR
    img = cv2.imread(path, flag)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")
    return img


def laplacian_focus_score(gray: np.ndarray) -> float:
    """Use Laplacian variance as a sharpness score. Higher usually means clearer focus."""

    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def choose_reference_index_from_grays(gray_images: list[np.ndarray]) -> int:
    if not gray_images:
        raise ValueError("No images found for registration.")
    scores = [laplacian_focus_score(gray) for gray in gray_images]
    return int(np.argmax(scores))


def get_warp_mode_cv2(warp_mode: str) -> int:
    warp_mode = warp_mode.lower()
    if warp_mode == "translation":
        return cv2.MOTION_TRANSLATION
    if warp_mode == "euclidean":
        return cv2.MOTION_EUCLIDEAN
    if warp_mode == "affine":
        return cv2.MOTION_AFFINE
    if warp_mode == "homography":
        return cv2.MOTION_HOMOGRAPHY
    raise ValueError(f"Unsupported warp_mode: {warp_mode}")


def init_warp_matrix(warp_mode: str) -> np.ndarray:
    if warp_mode.lower() == "homography":
        return np.eye(3, 3, dtype=np.float32)
    return np.eye(2, 3, dtype=np.float32)


def warp_image(
    image: np.ndarray,
    warp_matrix: np.ndarray,
    warp_mode: str,
    dsize: tuple[int, int],
) -> np.ndarray:
    if warp_mode.lower() == "homography":
        return cv2.warpPerspective(
            image,
            warp_matrix,
            dsize,
            flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    return cv2.warpAffine(
        image,
        warp_matrix,
        dsize,
        flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def _ensure_odd_gaussian_size(gaussian_size: int) -> int:
    if gaussian_size <= 0:
        return 1
    if gaussian_size % 2 == 0:
        return gaussian_size + 1
    return gaussian_size


def resize_gray(gray: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    return cv2.resize(gray, size_wh, interpolation=cv2.INTER_AREA)


def resize_color(color: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    return cv2.resize(color, size_wh, interpolation=cv2.INTER_LINEAR)


def _corrcoef_safe(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return 0.0
    a_std = float(a.std())
    b_std = float(b.std())
    if a_std <= 1e-8 or b_std <= 1e-8:
        return 0.0
    corr = np.corrcoef(a, b)[0, 1]
    if not np.isfinite(corr):
        return 0.0
    return float(corr)


def _resolve_ecc_chunk_iterations(warp_mode: str, total_iterations: int) -> int:
    mode = warp_mode.lower()
    default_chunk = {
        "translation": 16,
        "euclidean": 24,
        "affine": 32,
        "homography": 48,
    }.get(mode, 32)
    return max(8, min(int(total_iterations), default_chunk))


def _initial_step_scale(warp_mode: str) -> float:
    return {
        "translation": 1.0,
        "euclidean": 0.9,
        "affine": 0.7,
        "homography": 0.5,
    }.get(warp_mode.lower(), 0.7)


def _min_step_scale(warp_mode: str) -> float:
    return {
        "translation": 0.4,
        "euclidean": 0.25,
        "affine": 0.12,
        "homography": 0.08,
    }.get(warp_mode.lower(), 0.12)


def _max_plateau_rounds(warp_mode: str) -> int:
    return {
        "translation": 2,
        "euclidean": 2,
        "affine": 3,
        "homography": 3,
    }.get(warp_mode.lower(), 3)


def _blend_warp_matrix(
    current_warp: np.ndarray,
    candidate_warp: np.ndarray,
    step_scale: float,
    warp_mode: str,
) -> np.ndarray:
    if step_scale >= 0.999:
        return candidate_warp.astype(np.float32, copy=True)

    blended = current_warp.astype(np.float64) + float(step_scale) * (
        candidate_warp.astype(np.float64) - current_warp.astype(np.float64)
    )
    if warp_mode.lower() == "homography":
        if abs(float(blended[2, 2])) > 1e-8:
            blended = blended / float(blended[2, 2])
        else:
            blended[2, 2] = 1.0
    return blended.astype(np.float32)


def _compute_ecc_score(
    ref_gray: np.ndarray,
    mov_gray: np.ndarray,
    warp_matrix: np.ndarray,
    warp_mode: str,
    mask_threshold: float = 1.0 / 255.0,
) -> float:
    """
    Evaluate alignment quality after warping.

    Prefer OpenCV's ECC score on the valid overlap region.
    If ECC scoring fails or overlap is too small, fall back to Pearson correlation.
    """

    dsize = (int(ref_gray.shape[1]), int(ref_gray.shape[0]))
    warped = warp_image(mov_gray, warp_matrix, warp_mode, dsize).astype(np.float32, copy=False)
    ref_gray = ref_gray.astype(np.float32, copy=False)

    valid_mask = ((ref_gray > mask_threshold) & (warped > mask_threshold)).astype(np.uint8)
    if int(valid_mask.sum()) >= 64:
        try:
            score = cv2.computeECC(ref_gray, warped, valid_mask)
            if np.isfinite(score):
                return float(score)
        except Exception:
            pass
        ref_vals = ref_gray[valid_mask > 0]
        warped_vals = warped[valid_mask > 0]
    else:
        ref_vals = ref_gray.reshape(-1)
        warped_vals = warped.reshape(-1)

    return _corrcoef_safe(ref_vals, warped_vals)


def load_stack_once(image_paths: list[Path]) -> list[LoadedImage]:
    loaded: list[LoadedImage] = []
    for path in image_paths:
        color = read_image(path, as_gray=False)
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        loaded.append(LoadedImage(path=path, color=color, gray=gray))
    return loaded


def align_loaded_stack_shapes(
    loaded_images: list[LoadedImage],
    ref_idx: int,
) -> tuple[list[LoadedImage], tuple[int, int]]:
    """Resize all images to the reference size because ECC requires shape consistency."""

    ref_h, ref_w = loaded_images[ref_idx].color.shape[:2]
    aligned: list[LoadedImage] = []
    for item in loaded_images:
        if item.color.shape[:2] == (ref_h, ref_w):
            aligned.append(item)
            continue
        aligned.append(
            LoadedImage(
                path=item.path,
                color=resize_color(item.color, (ref_w, ref_h)),
                gray=resize_gray(item.gray, (ref_w, ref_h)),
            )
        )
    return aligned, (ref_h, ref_w)


def maybe_downsample_gray(gray: np.ndarray, downsample_scale: float) -> np.ndarray:
    if downsample_scale >= 0.999:
        return gray
    h, w = gray.shape[:2]
    new_w = max(32, int(round(w * downsample_scale)))
    new_h = max(32, int(round(h * downsample_scale)))
    if new_w == w and new_h == h:
        return gray
    return cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)


def upscale_warp_matrix(
    warp_matrix: np.ndarray,
    warp_mode: str,
    scale: float,
) -> np.ndarray:
    if scale >= 0.999:
        return warp_matrix.astype(np.float32, copy=True)

    s = float(scale)
    if warp_mode.lower() == "homography":
        w_small = warp_matrix.astype(np.float64)
        scale_mat = np.array(
            [[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        scale_inv = np.array(
            [[1.0 / s, 0.0, 0.0], [0.0, 1.0 / s, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        w_full = scale_inv @ w_small @ scale_mat
        return w_full.astype(np.float32)

    w_small = np.vstack([warp_matrix.astype(np.float64), [0.0, 0.0, 1.0]])
    scale_mat = np.array(
        [[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    scale_inv = np.array(
        [[1.0 / s, 0.0, 0.0], [0.0, 1.0 / s, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    w_full = scale_inv @ w_small @ scale_mat
    return w_full[:2, :].astype(np.float32)


def register_pair_ecc_gray(
    ref_gray: np.ndarray,
    mov_gray: np.ndarray,
    warp_mode: str = "affine",
    number_of_iterations: int = 1000,
    termination_eps: float = 1e-6,
    gaussian_size: int = 5,
    downsample_scale: float = 1.0,
) -> tuple[np.ndarray, float]:
    """
    Run ECC on grayscale images.

    This version is not a single blind call to findTransformECC. It adds:
    1) optional downsampling,
    2) chunked iteration,
    3) adaptive step damping,
    4) plateau / stall detection,
    so difficult stacks fail less violently.
    """

    if ref_gray.shape != mov_gray.shape:
        raise ValueError(f"Shape mismatch: ref={ref_gray.shape}, mov={mov_gray.shape}")

    ref_small = maybe_downsample_gray(ref_gray, downsample_scale).astype(np.float32, copy=False)
    mov_small = maybe_downsample_gray(mov_gray, downsample_scale).astype(np.float32, copy=False)

    warp_mode_cv2 = get_warp_mode_cv2(warp_mode)
    current_warp = init_warp_matrix(warp_mode)
    gauss = _ensure_odd_gaussian_size(gaussian_size)
    current_cc = _compute_ecc_score(ref_small, mov_small, current_warp, warp_mode)
    best_warp = current_warp.astype(np.float32, copy=True)
    best_cc = float(current_cc)

    chunk_iterations = _resolve_ecc_chunk_iterations(warp_mode, int(number_of_iterations))
    improvement_tol = max(float(termination_eps) * 10.0, 1e-4)
    step_scale = _initial_step_scale(warp_mode)
    min_step_scale = _min_step_scale(warp_mode)
    max_plateau_rounds = _max_plateau_rounds(warp_mode)
    remaining_iterations = int(max(1, number_of_iterations))
    stalled_rounds = 0
    errors: list[str] = []

    while remaining_iterations > 0:
        current_chunk = min(chunk_iterations, remaining_iterations)
        criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            int(current_chunk),
            float(termination_eps),
        )

        try:
            candidate_cc_raw, candidate_warp = cv2.findTransformECC(
                templateImage=ref_small,
                inputImage=mov_small,
                warpMatrix=current_warp.copy(),
                motionType=warp_mode_cv2,
                criteria=criteria,
                inputMask=None,
                gaussFiltSize=gauss,
            )
            candidate_warp = candidate_warp.astype(np.float32, copy=False)
            candidate_cc = _compute_ecc_score(ref_small, mov_small, candidate_warp, warp_mode)

            accepted_warp = candidate_warp
            accepted_cc = candidate_cc
            if step_scale < 0.999:
                damped_warp = _blend_warp_matrix(current_warp, candidate_warp, step_scale, warp_mode)
                damped_cc = _compute_ecc_score(ref_small, mov_small, damped_warp, warp_mode)
                if damped_cc > accepted_cc + improvement_tol:
                    accepted_warp = damped_warp
                    accepted_cc = damped_cc

            improvement = accepted_cc - current_cc
            if improvement > improvement_tol:
                current_warp = accepted_warp
                current_cc = accepted_cc
                if accepted_cc > best_cc:
                    best_warp = accepted_warp.astype(np.float32, copy=True)
                    best_cc = float(accepted_cc)
                step_scale = min(1.0, step_scale * 1.15)
                stalled_rounds = 0
            elif accepted_cc >= current_cc - improvement_tol:
                if accepted_cc > current_cc:
                    current_warp = accepted_warp
                    current_cc = accepted_cc
                    if accepted_cc > best_cc:
                        best_warp = accepted_warp.astype(np.float32, copy=True)
                        best_cc = float(accepted_cc)
                step_scale = max(min_step_scale, step_scale * 0.85)
                stalled_rounds += 1
                errors.append(
                    f"plateau: raw={float(candidate_cc_raw):.6f}, eval={accepted_cc:.6f}, step_scale={step_scale:.3f}"
                )
                if stalled_rounds >= max_plateau_rounds:
                    break
            else:
                step_scale = max(min_step_scale, step_scale * 0.5)
                stalled_rounds += 1
                errors.append(
                    f"stalled: raw={float(candidate_cc_raw):.6f}, eval={accepted_cc:.6f}, step_scale={step_scale:.3f}"
                )
                if stalled_rounds >= 2 and step_scale <= min_step_scale + 1e-8:
                    break
        except Exception as exc:
            errors.append(str(exc))
            step_scale = max(min_step_scale, step_scale * 0.5)
            stalled_rounds += 1
            if stalled_rounds >= 2 and step_scale <= min_step_scale + 1e-8:
                break

        remaining_iterations -= current_chunk
        if best_cc >= 0.9995:
            break

    if best_cc <= 0.0 and errors:
        raise RuntimeError("adaptive chunked ECC failed: " + " | ".join(errors))

    best_warp = upscale_warp_matrix(best_warp, warp_mode, downsample_scale)
    return best_warp, float(best_cc)


def build_adaptive_attempts(
    preferred_mode: str,
    number_of_iterations: int,
    termination_eps: float,
    gaussian_size: int,
) -> list[AdaptiveRegisterConfig]:
    """
    Adaptive registration plan:
    try simpler motion models first, because they converge more easily.
    """

    preferred_mode = preferred_mode.lower()
    attempts: list[AdaptiveRegisterConfig] = [
        AdaptiveRegisterConfig(
            warp_mode="translation",
            number_of_iterations=min(80, number_of_iterations),
            termination_eps=max(1e-4, termination_eps),
            gaussian_size=3 if gaussian_size >= 3 else gaussian_size,
            cc_accept=0.92,
            name="fast_translation",
        ),
        AdaptiveRegisterConfig(
            warp_mode="euclidean",
            number_of_iterations=min(160, max(100, number_of_iterations // 2)),
            termination_eps=max(1e-5, termination_eps),
            gaussian_size=5 if gaussian_size >= 5 else gaussian_size,
            cc_accept=0.88,
            name="medium_euclidean",
        ),
    ]

    if preferred_mode not in {"translation", "euclidean"}:
        attempts.append(
            AdaptiveRegisterConfig(
                warp_mode=preferred_mode,
                number_of_iterations=min(400, max(200, number_of_iterations)),
                termination_eps=termination_eps,
                gaussian_size=gaussian_size,
                cc_accept=0.82,
                name=f"preferred_{preferred_mode}",
            )
        )

    deduped: list[AdaptiveRegisterConfig] = []
    seen = set()
    for cfg in attempts:
        key = (
            cfg.warp_mode,
            cfg.number_of_iterations,
            cfg.termination_eps,
            cfg.gaussian_size,
            cfg.name,
        )
        if key not in seen:
            deduped.append(cfg)
            seen.add(key)
    return deduped


def register_pair_adaptive_gray(
    ref_gray: np.ndarray,
    mov_gray: np.ndarray,
    preferred_mode: str = "affine",
    number_of_iterations: int = 1000,
    termination_eps: float = 1e-6,
    gaussian_size: int = 5,
    downsample_scale: float = 1.0,
) -> tuple[np.ndarray, float, AdaptiveRegisterConfig, str]:
    attempts = build_adaptive_attempts(
        preferred_mode=preferred_mode,
        number_of_iterations=number_of_iterations,
        termination_eps=termination_eps,
        gaussian_size=gaussian_size,
    )

    best: dict[str, object] | None = None
    errors: list[str] = []

    for cfg in attempts:
        try:
            warp_matrix, cc = register_pair_ecc_gray(
                ref_gray=ref_gray,
                mov_gray=mov_gray,
                warp_mode=cfg.warp_mode,
                number_of_iterations=cfg.number_of_iterations,
                termination_eps=cfg.termination_eps,
                gaussian_size=cfg.gaussian_size,
                downsample_scale=downsample_scale,
            )

            if best is None or cc > float(best["cc"]):
                best = {"warp_matrix": warp_matrix, "cc": cc, "cfg": cfg}

            if cc >= cfg.cc_accept:
                msg = (
                    f"accepted@{cfg.name}; "
                    f"mode={cfg.warp_mode}; "
                    f"iters={cfg.number_of_iterations}; "
                    f"eps={cfg.termination_eps}; "
                    f"gauss={cfg.gaussian_size}; "
                    f"scale={downsample_scale}; "
                    f"cc_accept={cfg.cc_accept}"
                )
                return warp_matrix, cc, cfg, msg

            errors.append(f"{cfg.name}: low cc={cc:.6f} < {cfg.cc_accept:.6f}")
        except Exception as exc:
            errors.append(f"{cfg.name}: {exc}")

    if best is not None:
        cfg = best["cfg"]
        assert isinstance(cfg, AdaptiveRegisterConfig)
        msg = (
            f"best_effort@{cfg.name}; "
            f"mode={cfg.warp_mode}; "
            f"iters={cfg.number_of_iterations}; "
            f"eps={cfg.termination_eps}; "
            f"gauss={cfg.gaussian_size}; "
            f"scale={downsample_scale}; "
            f"cc={float(best['cc']):.6f}; "
            f"attempts={' | '.join(errors)}"
        )
        return best["warp_matrix"], float(best["cc"]), cfg, msg

    raise RuntimeError(f"adaptive ECC failed: {' | '.join(errors)}")


def _resolve_num_workers(num_workers: int, num_images: int) -> int:
    if num_images <= 1:
        return 1
    if num_workers is None or num_workers <= 0:
        cpu = os.cpu_count() or 1
        return max(1, min(cpu, num_images - 1, 4))
    return max(1, min(int(num_workers), num_images - 1))


def _register_one_image(
    index: int,
    item: LoadedImage,
    ref_idx: int,
    ref_color: np.ndarray,
    ref_gray_f32: np.ndarray,
    preferred_mode: str,
    number_of_iterations: int,
    termination_eps: float,
    gaussian_size: int,
    downsample_scale: float,
) -> tuple[int, np.ndarray, RegisterResult]:
    if index == ref_idx:
        return (
            index,
            ref_color.copy(),
            RegisterResult(
                image_name=item.path.name,
                success=True,
                cc=1.0,
                warp_mode=preferred_mode,
                message="reference image",
                attempt_name="reference",
                iterations=0,
            ),
        )

    try:
        mov_gray_f32 = item.gray.astype(np.float32) / 255.0
        warp_matrix, cc, used_cfg, detail_msg = register_pair_adaptive_gray(
            ref_gray=ref_gray_f32,
            mov_gray=mov_gray_f32,
            preferred_mode=preferred_mode,
            number_of_iterations=number_of_iterations,
            termination_eps=termination_eps,
            gaussian_size=gaussian_size,
            downsample_scale=downsample_scale,
        )
        warped = warp_image(
            item.color,
            warp_matrix,
            used_cfg.warp_mode,
            (ref_color.shape[1], ref_color.shape[0]),
        )
        return (
            index,
            warped,
            RegisterResult(
                image_name=item.path.name,
                success=detail_msg.startswith("accepted@"),
                cc=cc,
                warp_mode=used_cfg.warp_mode,
                message=detail_msg,
                attempt_name=used_cfg.name,
                iterations=int(used_cfg.number_of_iterations),
            ),
        )
    except Exception as exc:
        return (
            index,
            item.color,
            RegisterResult(
                image_name=item.path.name,
                success=False,
                cc=-1.0,
                warp_mode=preferred_mode,
                message=str(exc),
                attempt_name="failed_before_accept",
                iterations=0,
            ),
        )


def register_stack(
    image_paths: list[Path],
    warp_mode: str = "affine",
    number_of_iterations: int = 1000,
    termination_eps: float = 1e-6,
    gaussian_size: int = 5,
    downsample_scale: float = 1.0,
    num_workers: int = 1,
) -> tuple[int, list[np.ndarray], list[RegisterResult], RegisterStackProfile]:
    if len(image_paths) == 0:
        raise ValueError("No images to register.")

    stack_start = time.perf_counter()

    load_start = time.perf_counter()
    loaded = load_stack_once(image_paths)
    load_stack_seconds = time.perf_counter() - load_start

    ref_start = time.perf_counter()
    ref_idx = choose_reference_index_from_grays([item.gray for item in loaded])
    reference_selection_seconds = time.perf_counter() - ref_start

    shape_align_start = time.perf_counter()
    loaded, _ = align_loaded_stack_shapes(loaded, ref_idx)
    shape_align_seconds = time.perf_counter() - shape_align_start

    ref_color = loaded[ref_idx].color
    ref_gray_f32 = loaded[ref_idx].gray.astype(np.float32) / 255.0

    num_workers = _resolve_num_workers(num_workers, len(loaded))
    registered_images: list[np.ndarray | None] = [None] * len(loaded)
    logs: list[RegisterResult | None] = [None] * len(loaded)

    original_cv_threads = None
    if num_workers > 1:
        try:
            original_cv_threads = cv2.getNumThreads()
            cv2.setNumThreads(1)
        except Exception:
            original_cv_threads = None

    try:
        register_start = time.perf_counter()
        if num_workers <= 1:
            for i, item in enumerate(loaded):
                idx, reg_img, log = _register_one_image(
                    index=i,
                    item=item,
                    ref_idx=ref_idx,
                    ref_color=ref_color,
                    ref_gray_f32=ref_gray_f32,
                    preferred_mode=warp_mode,
                    number_of_iterations=number_of_iterations,
                    termination_eps=termination_eps,
                    gaussian_size=gaussian_size,
                    downsample_scale=downsample_scale,
                )
                registered_images[idx] = reg_img
                logs[idx] = log
        else:
            with ThreadPoolExecutor(max_workers=num_workers) as executor:
                futures = [
                    executor.submit(
                        _register_one_image,
                        i,
                        item,
                        ref_idx,
                        ref_color,
                        ref_gray_f32,
                        warp_mode,
                        number_of_iterations,
                        termination_eps,
                        gaussian_size,
                        downsample_scale,
                    )
                    for i, item in enumerate(loaded)
                ]
                for future in as_completed(futures):
                    idx, reg_img, log = future.result()
                    registered_images[idx] = reg_img
                    logs[idx] = log
        register_seconds = time.perf_counter() - register_start
    finally:
        if original_cv_threads is not None:
            try:
                cv2.setNumThreads(int(original_cv_threads))
            except Exception:
                pass

    total_seconds = time.perf_counter() - stack_start
    profile = RegisterStackProfile(
        num_images=len(loaded),
        resolved_num_workers=num_workers,
        load_stack_seconds=load_stack_seconds,
        reference_selection_seconds=reference_selection_seconds,
        shape_align_seconds=shape_align_seconds,
        register_seconds=register_seconds,
        total_seconds=total_seconds,
    )
    return ref_idx, list(registered_images), list(logs), profile


def save_registered_stack(
    image_paths: list[Path],
    registered_images: list[np.ndarray],
    output_dir: str | Path,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for src_path, reg_img in zip(image_paths, registered_images):
        out_path = output_dir / src_path.name
        ok = cv2.imwrite(str(out_path), reg_img)
        if not ok:
            raise ValueError(f"Failed to save registered image: {out_path}")


def save_register_meta(
    image_paths: list[Path],
    ref_idx: int,
    logs: list[RegisterResult],
    output_dir: str | Path,
    extra_meta: dict | None = None,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "reference_index": ref_idx,
        "reference_image": image_paths[ref_idx].name,
        "num_images": len(image_paths),
        "results": [asdict(x) for x in logs],
    }
    if extra_meta:
        meta.update(extra_meta)

    with open(output_dir / "register_meta.json", "w", encoding="utf-8") as file:
        json.dump(meta, file, indent=2, ensure_ascii=False)
