from __future__ import annotations

import cv2
import numpy as np


def build_decision_map(focus_stack: np.ndarray) -> np.ndarray:
    """
    focus_stack: [N, H, W]
    返回:
        decision_map: [H, W], 每个像素存最佳焦平面索引
    """
    if focus_stack.ndim != 3:
        raise ValueError(f"focus_stack should be [N,H,W], got shape={focus_stack.shape}")

    decision = np.argmax(focus_stack, axis=0).astype(np.int32)
    return decision


def build_confidence_map(focus_stack: np.ndarray) -> np.ndarray:
    """
    用 top1 - top2 表示局部置信度。
    返回:
        confidence_map: [H, W], float32
    """
    if focus_stack.ndim != 3:
        raise ValueError(f"focus_stack should be [N,H,W], got shape={focus_stack.shape}")

    sorted_vals = np.sort(focus_stack, axis=0)
    top1 = sorted_vals[-1]
    top2 = sorted_vals[-2] if focus_stack.shape[0] >= 2 else np.zeros_like(top1)
    conf = (top1 - top2).astype(np.float32)
    return conf


def smooth_decision_map(
    decision_map: np.ndarray,
    median_ksize: int = 5,
    morph_kernel_size: int = 3,
) -> np.ndarray:
    """
    对 decision map 做简单平滑，减少椒盐噪声。
    """
    dm = decision_map.astype(np.uint8)

    if median_ksize and median_ksize > 1:
        dm = cv2.medianBlur(dm, median_ksize)

    if morph_kernel_size and morph_kernel_size > 1:
        kernel = np.ones((morph_kernel_size, morph_kernel_size), np.uint8)
        dm = cv2.morphologyEx(dm, cv2.MORPH_OPEN, kernel)
        dm = cv2.morphologyEx(dm, cv2.MORPH_CLOSE, kernel)

    return dm.astype(np.int32)


def weak_smooth_low_confidence_regions(
    decision_map: np.ndarray,
    confidence_map: np.ndarray,
    low_conf_percentile: float = 30.0,
    median_ksize: int = 3,
    morph_kernel_size: int = 0,
) -> tuple[np.ndarray, float, float]:
    dm = decision_map.astype(np.int32, copy=True)
    conf = confidence_map.astype(np.float32, copy=False)

    percentile = float(np.clip(low_conf_percentile, 0.0, 100.0))
    threshold = float(np.percentile(conf, percentile))
    low_conf_mask = conf <= threshold

    weak = dm.astype(np.uint8)
    if median_ksize and median_ksize > 1:
        weak = cv2.medianBlur(weak, median_ksize)

    if morph_kernel_size and morph_kernel_size > 1:
        kernel = np.ones((morph_kernel_size, morph_kernel_size), np.uint8)
        weak = cv2.morphologyEx(weak, cv2.MORPH_CLOSE, kernel)

    smoothed = dm.copy()
    smoothed[low_conf_mask] = weak.astype(np.int32)[low_conf_mask]
    low_conf_ratio = float(np.mean(low_conf_mask.astype(np.float32)))
    return smoothed.astype(np.int32), threshold, low_conf_ratio


def normalize_to_uint8(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    min_v = float(x.min())
    max_v = float(x.max())

    if max_v - min_v < 1e-8:
        return np.zeros_like(x, dtype=np.uint8)

    y = (x - min_v) / (max_v - min_v)
    y = np.clip(y * 255.0, 0, 255).astype(np.uint8)
    return y


def decision_map_to_vis(decision_map: np.ndarray, num_levels: int) -> np.ndarray:
    """
    把 decision map 映射成可视化灰度图。
    """
    dm = decision_map.astype(np.float32)
    if num_levels <= 1:
        return np.zeros_like(dm, dtype=np.uint8)

    dm = dm / float(num_levels - 1)
    vis = np.clip(dm * 255.0, 0, 255).astype(np.uint8)
    return vis
