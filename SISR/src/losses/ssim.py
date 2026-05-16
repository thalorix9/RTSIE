from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _gaussian_window(window_size: int, sigma: float, channels: int, device, dtype):
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    window_2d = (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)
    return window_2d.expand(channels, 1, window_size, window_size).contiguous()


def ssim(prediction: torch.Tensor, target: torch.Tensor, window_size: int = 11, sigma: float = 1.5):
    channels = prediction.size(1)
    window = _gaussian_window(window_size, sigma, channels, prediction.device, prediction.dtype)
    mu_x = F.conv2d(prediction, window, padding=window_size // 2, groups=channels)
    mu_y = F.conv2d(target, window, padding=window_size // 2, groups=channels)
    sigma_x = F.conv2d(prediction * prediction, window, padding=window_size // 2, groups=channels) - mu_x**2
    sigma_y = F.conv2d(target * target, window, padding=window_size // 2, groups=channels) - mu_y**2
    sigma_xy = F.conv2d(prediction * target, window, padding=window_size // 2, groups=channels) - mu_x * mu_y

    c1 = 0.01**2
    c2 = 0.03**2
    numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x**2 + mu_y**2 + c1) * (sigma_x + sigma_y + c2)
    value = numerator / denominator.clamp_min(1e-6)
    return value.clamp(0.0, 1.0).mean()


class SSIMLoss(nn.Module):
    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return 1.0 - ssim(prediction, target)
