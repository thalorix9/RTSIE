from __future__ import annotations

from losses.ssim import ssim


def compute_ssim(prediction, target) -> float:
    return float(ssim(prediction, target).item())
