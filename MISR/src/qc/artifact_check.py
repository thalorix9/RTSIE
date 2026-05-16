from __future__ import annotations

import cv2
import numpy as np

from focus.ridge_hessian import ridge_hessian_map


def ensure_gray_uint8(img: np.ndarray) -> np.ndarray:
    if img is None:
        raise ValueError("Input image is None")
    if img.ndim == 2:
        gray = img
    elif img.ndim == 3 and img.shape[2] == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(f"Unsupported image shape: {img.shape}")
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def normalize_map(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    out = np.zeros_like(x, dtype=np.float32)
    finite_mask = np.isfinite(x)
    if not np.any(finite_mask):
        return out

    valid = x[finite_mask]
    vmin = float(valid.min())
    vmax = float(valid.max())
    denom = vmax - vmin
    if (not np.isfinite(vmin)) or (not np.isfinite(vmax)) or denom < eps:
        return out

    out[finite_mask] = (valid - vmin) / (denom + eps)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def finite_percentile(x: np.ndarray, percentile: float, default: float = 0.0) -> float:
    valid = np.asarray(x, dtype=np.float32)
    valid = valid[np.isfinite(valid)]
    if valid.size == 0:
        return float(default)
    return float(np.percentile(valid, percentile))


def finite_mean(x: np.ndarray, default: float = 0.0) -> float:
    valid = np.asarray(x, dtype=np.float32)
    valid = valid[np.isfinite(valid)]
    if valid.size == 0:
        return float(default)
    return float(valid.mean())


def summarize_mask(mask: np.ndarray) -> dict:
    mask01 = (mask > 0).astype(np.float32)
    return {
        "positive_ratio": float(mask01.mean()),
        "positive_pixels": int(mask01.sum()),
        "total_pixels": int(mask01.size),
    }


def build_decision_boundary_mask(
    decision_map: np.ndarray,
    dilate_ksize: int = 5,
) -> np.ndarray:
    decision_map = decision_map.astype(np.int32)
    boundary = np.zeros_like(decision_map, dtype=np.uint8)
    boundary[:-1, :] |= (decision_map[:-1, :] != decision_map[1:, :]).astype(np.uint8) * 255
    boundary[:, :-1] |= (decision_map[:, :-1] != decision_map[:, 1:]).astype(np.uint8) * 255

    if dilate_ksize and dilate_ksize > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_ksize, dilate_ksize))
        boundary = cv2.dilate(boundary, kernel, iterations=1)
    return boundary


def compute_boundary_artifact_map(
    decision_map: np.ndarray,
    fused_img: np.ndarray,
    dilate_ksize: int = 5,
    grad_ksize: int = 3,
    blur_ksize: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    gray = ensure_gray_uint8(fused_img)
    boundary_mask = build_decision_boundary_mask(decision_map, dilate_ksize=dilate_ksize)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=grad_ksize)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=grad_ksize)
    grad_mag = np.sqrt(gx * gx + gy * gy).astype(np.float32)
    if blur_ksize and blur_ksize > 1:
        grad_mag = cv2.GaussianBlur(grad_mag, (blur_ksize, blur_ksize), 0)

    artifact_map = grad_mag * (boundary_mask.astype(np.float32) / 255.0)
    return np.nan_to_num(artifact_map, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32), boundary_mask


def build_border_mask(
    shape_hw: tuple[int, int],
    border_width: int = 12,
) -> np.ndarray:
    h, w = shape_hw
    mask = np.zeros((h, w), dtype=np.uint8)
    bw = max(1, int(border_width))
    mask[:bw, :] = 255
    mask[-bw:, :] = 255
    mask[:, :bw] = 255
    mask[:, -bw:] = 255
    return mask


def compute_border_residue_map(
    img: np.ndarray,
    border_width: int = 12,
    low_intensity_threshold: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    gray = ensure_gray_uint8(img)
    border_mask = build_border_mask(gray.shape[:2], border_width=border_width)
    low_mask = (gray <= low_intensity_threshold).astype(np.uint8) * 255
    residue_map = low_mask.astype(np.float32) * (border_mask.astype(np.float32) / 255.0)
    return np.nan_to_num(residue_map, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32), border_mask


def build_low_conf_mask(
    confidence_map: np.ndarray,
    percentile: float = 20.0,
) -> np.ndarray:
    conf_norm = normalize_map(confidence_map)
    thr = finite_percentile(conf_norm, percentile, default=0.0)
    return (conf_norm <= thr).astype(np.uint8) * 255


def threshold_artifact_map(
    artifact_map: np.ndarray,
    percentile: float = 85.0,
) -> np.ndarray:
    x = np.asarray(artifact_map, dtype=np.float32)
    valid = x[np.isfinite(x)]
    if valid.size == 0:
        return np.zeros_like(x, dtype=np.uint8)

    max_v = float(valid.max())
    if (not np.isfinite(max_v)) or max_v < 1e-8:
        return np.zeros_like(x, dtype=np.uint8)

    thr = float(np.percentile(valid, percentile))
    return (np.isfinite(x) & (x >= thr) & (x > 0)).astype(np.uint8) * 255


def refine_mask(
    mask: np.ndarray,
    median_ksize: int = 5,
    morph_ksize: int = 5,
    min_component_area: int = 0,
) -> np.ndarray:
    out = mask.astype(np.uint8)
    if median_ksize and median_ksize >= 3 and median_ksize % 2 == 1:
        out = cv2.medianBlur(out, median_ksize)
    if morph_ksize and morph_ksize > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_ksize, morph_ksize))
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel)
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, kernel)
    if min_component_area and int(min_component_area) > 1:
        binary = (out > 0).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        filtered = np.zeros_like(binary, dtype=np.uint8)
        for label in range(1, num_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area >= int(min_component_area):
                filtered[labels == label] = 255
        out = filtered
    return out


def build_selected_reference_image(
    source_images: list[np.ndarray] | None,
    decision_map: np.ndarray,
) -> np.ndarray | None:
    if not source_images:
        return None

    h, w = decision_map.shape
    for img in source_images:
        if img.shape[:2] != (h, w):
            return None

    reference = np.zeros_like(source_images[0], dtype=source_images[0].dtype)
    valid_any = np.zeros((h, w), dtype=bool)
    for idx, img in enumerate(source_images):
        mask = decision_map == idx
        if not np.any(mask):
            continue
        reference[mask] = img[mask]
        valid_any |= mask

    if not np.all(valid_any):
        reference[~valid_any] = source_images[0][~valid_any]
    return reference


def compute_weight_uncertainty_map(
    weight_maps: dict | None,
    decision_map: np.ndarray,
) -> np.ndarray:
    if not weight_maps:
        return np.zeros(decision_map.shape, dtype=np.float32)

    selected_weight = np.asarray(weight_maps.get("selected_weight_map"), dtype=np.float32)
    weight_entropy = np.asarray(weight_maps.get("weight_entropy_map"), dtype=np.float32)
    weight_margin = np.asarray(weight_maps.get("weight_margin_map"), dtype=np.float32)
    if selected_weight.shape != decision_map.shape or weight_entropy.shape != decision_map.shape or weight_margin.shape != decision_map.shape:
        return np.zeros(decision_map.shape, dtype=np.float32)

    selected_weight = np.clip(selected_weight, 0.0, 1.0)
    weight_entropy = np.clip(weight_entropy, 0.0, 1.0)
    weight_margin = np.clip(weight_margin, 0.0, 1.0)

    dominant_mismatch = np.zeros(decision_map.shape, dtype=np.float32)
    dominant_index_map = weight_maps.get("dominant_index_map")
    if dominant_index_map is not None:
        dominant_index_map = np.asarray(dominant_index_map)
        if dominant_index_map.shape == decision_map.shape:
            dominant_mismatch = (
                dominant_index_map.astype(np.int32) != decision_map.astype(np.int32)
            ).astype(np.float32)

    uncertainty_map = (
        0.45 * weight_entropy
        + 0.30 * (1.0 - selected_weight)
        + 0.20 * (1.0 - weight_margin)
        + 0.05 * dominant_mismatch
    ).astype(np.float32)
    return np.clip(uncertainty_map, 0.0, 1.0).astype(np.float32)


def compute_structure_fidelity_maps(
    reference_img: np.ndarray | None,
    fused_img: np.ndarray,
    structure_percentile: float = 75.0,
    loss_blur_ksize: int = 5,
) -> tuple[np.ndarray, np.ndarray, float]:
    if reference_img is None:
        zeros = np.zeros(fused_img.shape[:2], dtype=np.float32)
        return zeros, np.zeros(fused_img.shape[:2], dtype=np.uint8), 1.0

    reference_ridge = normalize_map(ridge_hessian_map(reference_img))
    fused_ridge = normalize_map(ridge_hessian_map(fused_img))

    focus_thr = finite_percentile(reference_ridge, structure_percentile, default=1.0)
    structure_focus_mask = (reference_ridge >= focus_thr).astype(np.uint8) * 255
    structure_loss_map = np.maximum(reference_ridge - fused_ridge, 0.0)
    structure_loss_map *= structure_focus_mask.astype(np.float32) / 255.0
    if loss_blur_ksize and loss_blur_ksize > 1:
        structure_loss_map = cv2.GaussianBlur(structure_loss_map, (loss_blur_ksize, loss_blur_ksize), 0)

    focus_mask = structure_focus_mask > 0
    if np.any(focus_mask):
        preservation = np.minimum(
            fused_ridge[focus_mask] / (reference_ridge[focus_mask] + 1e-8),
            1.0,
        )
        preservation_score = float(np.clip(preservation.mean(), 0.0, 1.0))
    else:
        preservation_score = 1.0

    return structure_loss_map.astype(np.float32), structure_focus_mask.astype(np.uint8), preservation_score


def analyze_artifacts(
    decision_map: np.ndarray,
    primary_img: np.ndarray,
    source_images: list[np.ndarray] | None = None,
    confidence_map: np.ndarray | None = None,
    final_img: np.ndarray | None = None,
    weight_maps: dict | None = None,
    boundary_dilate_ksize: int = 5,
    boundary_grad_ksize: int = 3,
    boundary_blur_ksize: int = 5,
    border_width: int = 12,
    low_intensity_threshold: int = 8,
    artifact_percentile: float = 85.0,
    structure_percentile: float = 75.0,
    low_conf_percentile: float = 20.0,
    median_ksize: int = 5,
    morph_ksize: int = 5,
) -> dict:
    target_img = final_img if final_img is not None else primary_img

    boundary_artifact_map, boundary_mask = compute_boundary_artifact_map(
        decision_map=decision_map,
        fused_img=target_img,
        dilate_ksize=boundary_dilate_ksize,
        grad_ksize=boundary_grad_ksize,
        blur_ksize=boundary_blur_ksize,
    )
    border_residue_map, border_mask = compute_border_residue_map(
        target_img,
        border_width=border_width,
        low_intensity_threshold=low_intensity_threshold,
    )

    if confidence_map is not None:
        low_conf_mask = build_low_conf_mask(confidence_map, percentile=low_conf_percentile)
    else:
        low_conf_mask = np.zeros_like(boundary_mask, dtype=np.uint8)

    weight_uncertainty_map = compute_weight_uncertainty_map(weight_maps, decision_map)
    reference_img = build_selected_reference_image(source_images, decision_map)
    structure_loss_map, structure_focus_mask, structure_preservation_score = compute_structure_fidelity_maps(
        reference_img=reference_img,
        fused_img=target_img,
        structure_percentile=structure_percentile,
        loss_blur_ksize=boundary_blur_ksize,
    )

    boundary_norm = normalize_map(boundary_artifact_map)
    border_norm = normalize_map(border_residue_map)
    weight_uncertainty_norm = normalize_map(weight_uncertainty_map)
    structure_loss_norm = normalize_map(structure_loss_map)

    artifact_map = (
        0.25 * boundary_norm
        + 0.15 * border_norm
        + 0.25 * weight_uncertainty_norm
        + 0.35 * structure_loss_norm
    ).astype(np.float32)

    artifact_mask = threshold_artifact_map(artifact_map, percentile=artifact_percentile)
    overlap_mask = ((artifact_mask > 0) & (low_conf_mask > 0)).astype(np.uint8) * 255
    structure_loss_mask = threshold_artifact_map(structure_loss_map, percentile=artifact_percentile)

    artifact_mask = refine_mask(
        artifact_mask,
        median_ksize=median_ksize,
        morph_ksize=morph_ksize,
        min_component_area=128,
    )
    overlap_mask = refine_mask(
        overlap_mask,
        median_ksize=median_ksize,
        morph_ksize=morph_ksize,
        min_component_area=128,
    )
    structure_loss_mask = refine_mask(
        structure_loss_mask,
        median_ksize=median_ksize,
        morph_ksize=morph_ksize,
        min_component_area=128,
    )

    boundary_score = finite_mean(boundary_norm[boundary_mask > 0], default=0.0) if np.any(boundary_mask > 0) else 0.0
    border_residue_score = finite_mean(border_norm[border_mask > 0], default=0.0) if np.any(border_mask > 0) else 0.0
    weight_uncertainty_score = finite_mean(weight_uncertainty_norm, default=0.0)
    structure_loss_score = (
        finite_mean(structure_loss_norm[structure_focus_mask > 0], default=0.0)
        if np.any(structure_focus_mask > 0)
        else 0.0
    )
    lowconf_overlap_score = float((overlap_mask > 0).mean())

    artifact_score = float(
        0.25 * boundary_score
        + 0.15 * border_residue_score
        + 0.25 * weight_uncertainty_score
        + 0.35 * structure_loss_score
    )

    return {
        "artifact_score": artifact_score,
        "boundary_artifact_score": boundary_score,
        "border_residue_score": border_residue_score,
        "weight_uncertainty_score": weight_uncertainty_score,
        "structure_loss_score": structure_loss_score,
        "structure_preservation_score": structure_preservation_score,
        "lowconf_overlap_score": lowconf_overlap_score,
        "artifact_map": artifact_map.astype(np.float32),
        "artifact_mask": artifact_mask.astype(np.uint8),
        "overlap_mask": overlap_mask.astype(np.uint8),
        "boundary_mask": boundary_mask.astype(np.uint8),
        "border_mask": border_mask.astype(np.uint8),
        "low_conf_mask": low_conf_mask.astype(np.uint8),
        "weight_uncertainty_map": weight_uncertainty_map.astype(np.float32),
        "structure_loss_map": structure_loss_map.astype(np.float32),
        "structure_loss_mask": structure_loss_mask.astype(np.uint8),
        "structure_focus_mask": structure_focus_mask.astype(np.uint8),
        "artifact_mask_summary": summarize_mask(artifact_mask),
        "overlap_mask_summary": summarize_mask(overlap_mask),
        "structure_loss_mask_summary": summarize_mask(structure_loss_mask),
        "structure_focus_mask_summary": summarize_mask(structure_focus_mask),
    }
