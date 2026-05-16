from __future__ import annotations

from torch import nn

from .blocks import LiteMultiScaleRestoreBlock, SkipFusionBlock, UpsampleBlock


def make_stage(channels: int, depth: int, block_cls=LiteMultiScaleRestoreBlock) -> nn.Sequential:
    return nn.Sequential(*[block_cls(channels) for _ in range(depth)])


class Decoder(nn.Module):
    def __init__(self, dims: list[int], block_counts: list[int], block_cls=LiteMultiScaleRestoreBlock) -> None:
        super().__init__()
        self.up2 = UpsampleBlock(dims[2], dims[1])
        self.fuse2 = SkipFusionBlock(dims[1], dims[1], dims[1])
        self.stage2 = make_stage(dims[1], block_counts[3], block_cls)

        self.up1 = UpsampleBlock(dims[1], dims[0])
        self.fuse1 = SkipFusionBlock(dims[0], dims[0], dims[0])
        self.stage1 = make_stage(dims[0], block_counts[4], block_cls)

    def forward(self, x1, x2, bottleneck):
        y = self.up2(bottleneck)
        y = self.stage2(self.fuse2(x2, y))
        y = self.up1(y)
        y = self.stage1(self.fuse1(x1, y))
        return y
