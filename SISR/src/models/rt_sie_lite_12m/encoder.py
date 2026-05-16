from __future__ import annotations

from torch import nn

from .blocks import DownsampleBlock, LiteMultiScaleRestoreBlock


def make_stage(channels: int, depth: int, block_cls=LiteMultiScaleRestoreBlock) -> nn.Sequential:
    return nn.Sequential(*[block_cls(channels) for _ in range(depth)])


class Encoder(nn.Module):
    def __init__(self, dims: list[int], block_counts: list[int], block_cls=LiteMultiScaleRestoreBlock) -> None:
        super().__init__()
        self.stage1 = make_stage(dims[0], block_counts[0], block_cls)
        self.down1 = DownsampleBlock(dims[0], dims[1])
        self.stage2 = make_stage(dims[1], block_counts[1], block_cls)
        self.down2 = DownsampleBlock(dims[1], dims[2])

    def forward(self, x):
        x1 = self.stage1(x)
        x2 = self.stage2(self.down1(x1))
        x3 = self.down2(x2)
        return x1, x2, x3
