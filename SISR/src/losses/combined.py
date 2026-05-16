from __future__ import annotations

from torch import nn

from .gradient import GradientConsistencyLoss
from .pixel import L1PixelLoss
from .ssim import SSIMLoss


class CombinedSISRLoss(nn.Module):
    def __init__(self, l1_weight: float = 1.0, ssim_weight: float = 0.2, gradient_weight: float = 0.05) -> None:
        super().__init__()
        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight
        self.gradient_weight = gradient_weight
        self.l1 = L1PixelLoss()
        self.ssim = SSIMLoss()
        self.gradient = GradientConsistencyLoss()

    def forward(self, prediction, target):
        l1_value = self.l1(prediction, target)
        total = self.l1_weight * l1_value
        if self.ssim_weight > 0:
            ssim_value = self.ssim(prediction, target)
            total = total + self.ssim_weight * ssim_value
        else:
            ssim_value = prediction.new_tensor(0.0)
        if self.gradient_weight > 0:
            gradient_value = self.gradient(prediction, target)
            total = total + self.gradient_weight * gradient_value
        else:
            gradient_value = prediction.new_tensor(0.0)
        return {
            "loss": total,
            "l1": l1_value.detach(),
            "ssim": ssim_value.detach(),
            "gradient": gradient_value.detach(),
        }
