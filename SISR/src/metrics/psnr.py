from __future__ import annotations

import math
import torch


def compute_psnr(prediction: torch.Tensor, target: torch.Tensor, max_value: float = 1.0) -> float:
    mse = torch.mean((prediction - target) ** 2).item()
    if mse <= 1e-12:
        return float("inf")
    return 20.0 * math.log10(max_value) - 10.0 * math.log10(mse)

