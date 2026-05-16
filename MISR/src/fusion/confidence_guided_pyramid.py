from __future__ import annotations

from typing import Any, Dict, List

import cv2
import numpy as np


def build_one_hot_masks(decision_map: np.ndarray, num_levels: int) -> np.ndarray:
    h, w = decision_map.shape
    masks = np.zeros((num_levels, h, w), dtype=np.float32)
    for i in range(num_levels):
        masks[i] = (decision_map == i).astype(np.float32)
    return masks


def smooth_masks(masks: np.ndarray, ksize: int = 9) -> np.ndarray:
    smoothed = np.stack(
        [cv2.GaussianBlur(masks[i], (ksize, ksize), 0) for i in range(masks.shape[0])],
        axis=0,
    )
    denom = np.sum(smoothed, axis=0, keepdims=True) + 1e-8
    return (smoothed / denom).astype(np.float32)


def normalize_confidence(
    confidence_map: np.ndarray,
    low_percentile: float = 10.0,
    high_percentile: float = 95.0,
) -> np.ndarray:
    conf = confidence_map.astype(np.float32, copy=False)
    lo = float(np.percentile(conf, low_percentile))
    hi = float(np.percentile(conf, high_percentile))
    if hi - lo < 1e-8:
        return np.zeros_like(conf, dtype=np.float32)
    conf = np.clip(conf, lo, hi)
    conf = (conf - lo) / (hi - lo)
    return conf.astype(np.float32)


def build_confidence_guided_weights(
    decision_map: np.ndarray,
    confidence_map: np.ndarray,
    num_levels: int,
    mask_blur_ksize: int = 9,
    low_percentile: float = 10.0,
    high_percentile: float = 95.0,
) -> np.ndarray:
    hard_masks = build_one_hot_masks(decision_map, num_levels)
    soft_masks = smooth_masks(hard_masks, ksize=mask_blur_ksize)
    confidence_norm = normalize_confidence(
        confidence_map,
        low_percentile=low_percentile,
        high_percentile=high_percentile,
    )
    hard_weight = confidence_norm[None, ...]
    weights = hard_weight * hard_masks + (1.0 - hard_weight) * soft_masks
    denom = np.sum(weights, axis=0, keepdims=True) + 1e-8
    return (weights / denom).astype(np.float32)


def summarize_weight_volume(
    weights: np.ndarray,
    decision_map: np.ndarray,
) -> Dict[str, Any]:
    num_imgs = int(weights.shape[0])
    if num_imgs < 1:
        raise ValueError("weights must contain at least one image axis")

    sorted_weights = np.sort(weights, axis=0)
    selected_weight_map = np.take_along_axis(
        weights,
        decision_map[None, ...].astype(np.intp),
        axis=0,
    )[0].astype(np.float32)
    max_weight_map = sorted_weights[-1].astype(np.float32)
    if num_imgs > 1:
        second_weight_map = sorted_weights[-2].astype(np.float32)
        weight_margin_map = (max_weight_map - second_weight_map).astype(np.float32)
        entropy_norm = float(np.log(float(num_imgs)))
    else:
        second_weight_map = np.zeros_like(max_weight_map, dtype=np.float32)
        weight_margin_map = np.zeros_like(max_weight_map, dtype=np.float32)
        entropy_norm = 1.0

    weight_entropy_map = -np.sum(weights * np.log(np.clip(weights, 1e-8, 1.0)), axis=0)
    if entropy_norm > 1e-8:
        weight_entropy_map = weight_entropy_map / entropy_norm
    weight_entropy_map = np.clip(weight_entropy_map, 0.0, 1.0).astype(np.float32)

    dominant_index_map = np.argmax(weights, axis=0)
    if num_imgs <= np.iinfo(np.uint8).max:
        dominant_index_map = dominant_index_map.astype(np.uint8)
    else:
        dominant_index_map = dominant_index_map.astype(np.uint16)

    flattened = weights.reshape(num_imgs, -1)
    source_weight_mean = flattened.mean(axis=1).astype(np.float32)

    return {
        "selected_weight_map": selected_weight_map,
        "max_weight_map": max_weight_map,
        "second_weight_map": second_weight_map,
        "weight_margin_map": weight_margin_map,
        "weight_entropy_map": weight_entropy_map,
        "dominant_index_map": dominant_index_map,
        "source_weight_mean": source_weight_mean,
        "selected_weight_mean": float(selected_weight_map.mean()),
        "selected_weight_p10": float(np.percentile(selected_weight_map, 10)),
        "selected_weight_p50": float(np.percentile(selected_weight_map, 50)),
        "selected_weight_p90": float(np.percentile(selected_weight_map, 90)),
        "weight_margin_mean": float(weight_margin_map.mean()),
        "weight_margin_p10": float(np.percentile(weight_margin_map, 10)),
        "weight_margin_p50": float(np.percentile(weight_margin_map, 50)),
        "weight_margin_p90": float(np.percentile(weight_margin_map, 90)),
        "weight_entropy_mean": float(weight_entropy_map.mean()),
        "weight_entropy_p10": float(np.percentile(weight_entropy_map, 10)),
        "weight_entropy_p50": float(np.percentile(weight_entropy_map, 50)),
        "weight_entropy_p90": float(np.percentile(weight_entropy_map, 90)),
    }


def gaussian_pyramid(img: np.ndarray, levels: int) -> List[np.ndarray]:
    gp = [img.astype(np.float32)]
    for _ in range(levels - 1):
        gp.append(cv2.pyrDown(gp[-1]))
    return gp


def laplacian_pyramid(img: np.ndarray, levels: int) -> List[np.ndarray]:
    gp = gaussian_pyramid(img, levels)
    lp = []
    for i in range(levels - 1):
        size = (gp[i].shape[1], gp[i].shape[0])
        up = cv2.pyrUp(gp[i + 1], dstsize=size)
        lp.append(gp[i] - up)
    lp.append(gp[-1])
    return lp


def reconstruct_from_laplacian(lp: List[np.ndarray]) -> np.ndarray:
    img = lp[-1]
    for i in range(len(lp) - 2, -1, -1):
        size = (lp[i].shape[1], lp[i].shape[0])
        img = cv2.pyrUp(img, dstsize=size) + lp[i]
    return img


def fuse_by_confidence_guided_pyramid(
    images: List[np.ndarray],
    decision_map: np.ndarray,
    confidence_map: np.ndarray,
    levels: int = 4,
    mask_blur_ksize: int = 9,
    confidence_low_percentile: float = 10.0,
    confidence_high_percentile: float = 95.0,
    return_debug: bool = False,
) -> np.ndarray | tuple[np.ndarray, Dict[str, Any]]:
    if len(images) == 0:
        raise ValueError("No images provided for fusion.")

    h, w = images[0].shape[:2]
    for i, img in enumerate(images):
        if img.shape[:2] != (h, w):
            raise ValueError(f"Image {i} shape mismatch: {img.shape[:2]} vs {(h, w)}")
    if decision_map.shape != (h, w):
        raise ValueError(f"Decision map shape mismatch: {decision_map.shape} vs {(h, w)}")
    if confidence_map.shape != (h, w):
        raise ValueError(f"Confidence map shape mismatch: {confidence_map.shape} vs {(h, w)}")

    num_imgs = len(images)
    is_color = images[0].ndim == 3
    confidence_norm_map = normalize_confidence(
        confidence_map,
        low_percentile=confidence_low_percentile,
        high_percentile=confidence_high_percentile,
    )
    weights = build_confidence_guided_weights(
        decision_map=decision_map,
        confidence_map=confidence_map,
        num_levels=num_imgs,
        mask_blur_ksize=mask_blur_ksize,
        low_percentile=confidence_low_percentile,
        high_percentile=confidence_high_percentile,
    )
    debug_info = None
    if return_debug:
        debug_info = summarize_weight_volume(weights, decision_map)
        debug_info.update(
            {
                "confidence_norm_map": confidence_norm_map.astype(np.float32),
                "levels": int(levels),
                "mask_blur_ksize": int(mask_blur_ksize),
                "confidence_low_percentile": float(confidence_low_percentile),
                "confidence_high_percentile": float(confidence_high_percentile),
            }
        )

    img_lps = [laplacian_pyramid(img.astype(np.float32), levels) for img in images]
    weight_gps = [gaussian_pyramid(weights[i], levels) for i in range(num_imgs)]

    fused_lp = []
    for lvl in range(levels):
        fused_level = np.zeros_like(img_lps[0][lvl], dtype=np.float32)
        for i in range(num_imgs):
            if is_color:
                fused_level += img_lps[i][lvl] * weight_gps[i][lvl][..., None]
            else:
                fused_level += img_lps[i][lvl] * weight_gps[i][lvl]
        fused_lp.append(fused_level)

    fused = reconstruct_from_laplacian(fused_lp)
    fused = np.clip(fused, 0, 255).astype(np.uint8)
    if return_debug:
        return fused, debug_info
    return fused
