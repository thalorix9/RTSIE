from __future__ import annotations

import cv2
import numpy as np

from .tenengrad import tenengrad_map
from .laplacian import laplacian_map


def mixed_ten_lap_components(
    img: np.ndarray,
    ten_ksize: int = 3,
    ten_smooth_ksize: int = 5,
    lap_ksize: int = 3,
    lap_smooth_ksize: int = 5,
    lap_use_abs: bool = True,
    lap_square_response: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    fmap_ten = tenengrad_map(
        img,
        ksize=ten_ksize,
        smooth_ksize=ten_smooth_ksize,
    ).astype(np.float32)

    fmap_lap = laplacian_map(
        img,
        ksize=lap_ksize,
        smooth_ksize=lap_smooth_ksize,
        use_abs=lap_use_abs,
        square_response=lap_square_response,
    ).astype(np.float32)
    return fmap_ten, fmap_lap


def normalize_focus_map(
    fmap: np.ndarray,
    eps: float = 1e-8,
    method: str = "minmax",
) -> np.ndarray:
    """
    将 focus map 归一化到 [0, 1]。

    参数:
        fmap: 输入响应图
        eps: 防止除零
        method:
            - "minmax": 全图 min-max 归一化
            - "percentile": 1%~99% 分位截断后归一化

    返回:
        float32，范围约为 [0, 1]
    """
    fmap = fmap.astype(np.float32)

    if method == "minmax":
        vmin = float(np.min(fmap))
        vmax = float(np.max(fmap))
        return ((fmap - vmin) / (vmax - vmin + eps)).astype(np.float32)

    if method == "percentile":
        lo = float(np.percentile(fmap, 1.0))
        hi = float(np.percentile(fmap, 99.0))
        fmap = np.clip(fmap, lo, hi)
        return ((fmap - lo) / (hi - lo + eps)).astype(np.float32)

    raise ValueError(f"Unsupported normalize method: {method}")


def normalize_focus_map_with_bounds(
    fmap: np.ndarray,
    low: float,
    high: float,
    eps: float = 1e-8,
) -> np.ndarray:
    fmap = fmap.astype(np.float32)
    lo = float(low)
    hi = float(high)
    if hi - lo < eps:
        return np.zeros_like(fmap, dtype=np.float32)
    fmap = np.clip(fmap, lo, hi)
    return ((fmap - lo) / (hi - lo + eps)).astype(np.float32)


def mix_normalized_focus_maps(
    fmap_ten: np.ndarray,
    fmap_lap: np.ndarray,
    alpha: float = 0.5,
    beta: float = 0.5,
    final_smooth_ksize: int = 0,
) -> np.ndarray:
    if alpha < 0 or beta < 0:
        raise ValueError("alpha and beta must be non-negative")

    weight_sum = alpha + beta
    if weight_sum <= 0:
        raise ValueError("alpha + beta must be > 0")

    fmap_mix = (alpha * fmap_ten + beta * fmap_lap) / weight_sum
    fmap_mix = fmap_mix.astype(np.float32)

    if final_smooth_ksize and final_smooth_ksize > 1:
        fmap_mix = cv2.GaussianBlur(
            fmap_mix,
            (final_smooth_ksize, final_smooth_ksize),
            0,
        )
    return fmap_mix.astype(np.float32)


def mixed_ten_lap_map(
    img: np.ndarray,
    ten_ksize: int = 3,
    ten_smooth_ksize: int = 5,
    lap_ksize: int = 3,
    lap_smooth_ksize: int = 5,
    lap_use_abs: bool = True,
    lap_square_response: bool = False,
    alpha: float = 0.5,
    beta: float = 0.5,
    norm_method: str = "minmax",
    final_smooth_ksize: int = 0,
) -> np.ndarray:
    """
    Tenengrad + Laplacian 混合 focus map。

    混合方式:
        F_mix = alpha * norm(F_ten) + beta * norm(F_lap)

    参数:
        img: 输入图像
        ten_ksize: Tenengrad Sobel 核大小
        ten_smooth_ksize: Tenengrad 输出平滑核
        lap_ksize: Laplacian 核大小
        lap_smooth_ksize: Laplacian 输出平滑核
        lap_use_abs: Laplacian 是否取绝对值
        lap_square_response: Laplacian 是否平方增强
        alpha: Tenengrad 权重
        beta: Laplacian 权重
        norm_method: "minmax" 或 "percentile"
        final_smooth_ksize: 混合后是否再做一次高斯平滑

    返回:
        float32，shape 与输入灰度图一致
    """
    if alpha < 0 or beta < 0:
        raise ValueError("alpha and beta must be non-negative")

    weight_sum = alpha + beta
    if weight_sum <= 0:
        raise ValueError("alpha + beta must be > 0")

    fmap_ten, fmap_lap = mixed_ten_lap_components(
        img,
        ten_ksize=ten_ksize,
        ten_smooth_ksize=ten_smooth_ksize,
        lap_ksize=lap_ksize,
        lap_smooth_ksize=lap_smooth_ksize,
        lap_use_abs=lap_use_abs,
        lap_square_response=lap_square_response,
    )

    fmap_ten = normalize_focus_map(fmap_ten, method=norm_method)
    fmap_lap = normalize_focus_map(fmap_lap, method=norm_method)

    return mix_normalized_focus_maps(
        fmap_ten=fmap_ten,
        fmap_lap=fmap_lap,
        alpha=alpha,
        beta=beta,
        final_smooth_ksize=final_smooth_ksize,
    )
