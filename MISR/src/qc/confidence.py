from __future__ import annotations

import cv2
import numpy as np


def normalize_confidence_map(conf_map: np.ndarray) -> np.ndarray:
    """
    Normalize an arbitrary confidence map into [0, 1].
    Ignore NaN/Inf, and return all zeros when the valid dynamic range is degenerate.
    """
    conf = np.asarray(conf_map, dtype=np.float32)
    out = np.zeros_like(conf, dtype=np.float32)

    finite_mask = np.isfinite(conf)
    if not np.any(finite_mask):
        return out

    valid = conf[finite_mask]
    min_v = float(valid.min())
    max_v = float(valid.max())
    denom = max_v - min_v

    if (not np.isfinite(min_v)) or (not np.isfinite(max_v)) or (not np.isfinite(denom)) or denom < 1e-8:
        return out

    out[finite_mask] = (valid - min_v) / denom
    out = np.clip(out, 0.0, 1.0)
    return out.astype(np.float32)


def refine_ignore_mask(
    mask: np.ndarray,
    median_ksize: int = 5,
    morph_kernel_size: int = 3,
    min_component_area: int = 0,
) -> np.ndarray:
    """
    Smooth and refine the ignore mask with median and morphology filters.
    """
    m = mask.astype(np.uint8)

    if median_ksize and median_ksize >= 3 and median_ksize % 2 == 1:
        m = cv2.medianBlur(m, median_ksize)

    if morph_kernel_size and morph_kernel_size > 1:
        kernel = np.ones((morph_kernel_size, morph_kernel_size), np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)

    if min_component_area and int(min_component_area) > 1:
        binary = (m > 0).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        filtered = np.zeros_like(binary, dtype=np.uint8)
        for label in range(1, num_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area >= int(min_component_area):
                filtered[labels == label] = 255
        m = filtered

    return m


def summarize_confidence(conf_map: np.ndarray) -> dict:
    conf_norm = normalize_confidence_map(conf_map)
    return {
        "min": float(conf_norm.min()),
        "max": float(conf_norm.max()),
        "mean": float(conf_norm.mean()),
        "std": float(conf_norm.std()),
        "p10": float(np.percentile(conf_norm, 10)),
        "p20": float(np.percentile(conf_norm, 20)),
        "p50": float(np.percentile(conf_norm, 50)),
        "p80": float(np.percentile(conf_norm, 80)),
        "p90": float(np.percentile(conf_norm, 90)),
    }
