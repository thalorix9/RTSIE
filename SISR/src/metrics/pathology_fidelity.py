from __future__ import annotations

import torch
from torch.nn import functional as F


def _normalize_similarity(error: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    scale = reference.abs().mean(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    score = 1.0 - (error / scale)
    return score.clamp(0.0, 1.0)


def _sobel_magnitude(x: torch.Tensor) -> torch.Tensor:
    kernel_x = torch.tensor(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
        device=x.device,
        dtype=x.dtype,
    ).view(1, 1, 3, 3)
    kernel_y = torch.tensor(
        [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
        device=x.device,
        dtype=x.dtype,
    ).view(1, 1, 3, 3)
    channels = x.size(1)
    gx = F.conv2d(x, kernel_x.expand(channels, 1, 3, 3), padding=1, groups=channels)
    gy = F.conv2d(x, kernel_y.expand(channels, 1, 3, 3), padding=1, groups=channels)
    return torch.sqrt(gx.pow(2) + gy.pow(2) + 1e-6)


def _laplacian(x: torch.Tensor) -> torch.Tensor:
    kernel = torch.tensor(
        [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
        device=x.device,
        dtype=x.dtype,
    ).view(1, 1, 3, 3)
    channels = x.size(1)
    return F.conv2d(x, kernel.expand(channels, 1, 3, 3), padding=1, groups=channels)


def _local_contrast(x: torch.Tensor, kernel_size: int = 7) -> torch.Tensor:
    padding = kernel_size // 2
    mean = F.avg_pool2d(x, kernel_size=kernel_size, stride=1, padding=padding)
    sq_mean = F.avg_pool2d(x * x, kernel_size=kernel_size, stride=1, padding=padding)
    variance = (sq_mean - mean * mean).clamp_min(0.0)
    return torch.sqrt(variance + 1e-6)


def compute_pathology_feature_fidelity(
    prediction: torch.Tensor,
    target: torch.Tensor,
    return_components: bool = False,
):
    grad_pred = _sobel_magnitude(prediction)
    grad_tgt = _sobel_magnitude(target)
    grad_score = _normalize_similarity((grad_pred - grad_tgt).abs().mean(dim=(-2, -1), keepdim=True), grad_tgt)

    lap_pred = _laplacian(prediction)
    lap_tgt = _laplacian(target)
    texture_score = _normalize_similarity((lap_pred - lap_tgt).abs().mean(dim=(-2, -1), keepdim=True), lap_tgt)

    contrast_pred = _local_contrast(prediction)
    contrast_tgt = _local_contrast(target)
    contrast_score = _normalize_similarity(
        (contrast_pred - contrast_tgt).abs().mean(dim=(-2, -1), keepdim=True),
        contrast_tgt,
    )

    score = (grad_score + texture_score + contrast_score) / 3.0
    result = {
        "pathology_feature_fidelity": float(score.mean().item()),
        "edge_fidelity": float(grad_score.mean().item()),
        "texture_fidelity": float(texture_score.mean().item()),
        "contrast_fidelity": float(contrast_score.mean().item()),
    }
    if return_components:
        return result
    return result["pathology_feature_fidelity"]
