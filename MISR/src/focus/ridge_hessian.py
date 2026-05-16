from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np

from .tenengrad import ensure_gray_uint8


def _scale_normalized_hessian(gray: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gray_f32 = ensure_gray_uint8(gray).astype(np.float32)
    blurred = cv2.GaussianBlur(gray_f32, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma))

    dxx = cv2.Sobel(blurred, cv2.CV_32F, 2, 0, ksize=3)
    dxy = cv2.Sobel(blurred, cv2.CV_32F, 1, 1, ksize=3)
    dyy = cv2.Sobel(blurred, cv2.CV_32F, 0, 2, ksize=3)

    scale = float(sigma) * float(sigma)
    return dxx * scale, dxy * scale, dyy * scale


def _ordered_hessian_eigenvalues(
    dxx: np.ndarray,
    dxy: np.ndarray,
    dyy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    trace = dxx + dyy
    delta = np.sqrt(np.maximum((dxx - dyy) * (dxx - dyy) + 4.0 * dxy * dxy, 0.0))
    lambda1 = 0.5 * (trace - delta)
    lambda2 = 0.5 * (trace + delta)

    abs1 = np.abs(lambda1)
    abs2 = np.abs(lambda2)
    small = np.where(abs1 <= abs2, lambda1, lambda2)
    large = np.where(abs1 <= abs2, lambda2, lambda1)
    return small.astype(np.float32), large.astype(np.float32)


def ridge_hessian_map(
    img: np.ndarray,
    sigmas: Iterable[float] = (1.0, 2.0, 3.0),
    beta: float = 0.5,
    smooth_ksize: int = 3,
) -> np.ndarray:
    gray = ensure_gray_uint8(img)
    beta_sq = max(float(beta) * float(beta), 1e-8)
    best_response: np.ndarray | None = None

    for sigma in sigmas:
        dxx, dxy, dyy = _scale_normalized_hessian(gray, float(sigma))
        small, large = _ordered_hessian_eigenvalues(dxx, dxy, dyy)

        abs_small = np.abs(small)
        abs_large = np.abs(large)
        ridge_ratio = abs_small / (abs_large + 1e-8)
        linearity = np.exp(-(ridge_ratio * ridge_ratio) / (2.0 * beta_sq))
        structness = abs_large
        response = (linearity * structness).astype(np.float32)

        if smooth_ksize and smooth_ksize > 1:
            response = cv2.GaussianBlur(response, (smooth_ksize, smooth_ksize), 0)

        if best_response is None:
            best_response = response
        else:
            best_response = np.maximum(best_response, response).astype(np.float32)

    if best_response is None:
        raise ValueError("sigmas must contain at least one scale")
    return best_response.astype(np.float32)
