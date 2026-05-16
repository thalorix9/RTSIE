from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class GradientConsistencyLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        kernel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        kernel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        self.register_buffer("kernel_x", kernel_x.view(1, 1, 3, 3))
        self.register_buffer("kernel_y", kernel_y.view(1, 1, 3, 3))

    def _gradients(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        channels = x.size(1)
        kernel_x = self.kernel_x.to(device=x.device, dtype=x.dtype).expand(channels, 1, 3, 3)
        kernel_y = self.kernel_y.to(device=x.device, dtype=x.dtype).expand(channels, 1, 3, 3)
        grad_x = F.conv2d(x, kernel_x, padding=1, groups=channels)
        grad_y = F.conv2d(x, kernel_y, padding=1, groups=channels)
        return grad_x, grad_y

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_x, pred_y = self._gradients(prediction)
        tgt_x, tgt_y = self._gradients(target)
        return F.l1_loss(pred_x, tgt_x) + F.l1_loss(pred_y, tgt_y)
