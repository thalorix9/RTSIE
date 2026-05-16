from __future__ import annotations

import cv2
import numpy as np


def ensure_gray_uint8(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    return img


def tenengrad_map(
    img: np.ndarray,
    ksize: int = 3,
    smooth_ksize: int = 5,
) -> np.ndarray:
    """
    返回单张图像的 Tenengrad focus map，float32，形状与输入灰度图一致。
    """
    gray = ensure_gray_uint8(img)

    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=ksize)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=ksize)

    score = grad_x * grad_x + grad_y * grad_y

    if smooth_ksize and smooth_ksize > 1:
        score = cv2.GaussianBlur(score, (smooth_ksize, smooth_ksize), 0)

    return score.astype(np.float32)


def normalize_to_uint8(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    min_v = float(x.min())
    max_v = float(x.max())

    if max_v - min_v < 1e-8:
        return np.zeros_like(x, dtype=np.uint8)

    y = (x - min_v) / (max_v - min_v)
    y = np.clip(y * 255.0, 0, 255).astype(np.uint8)
    return y