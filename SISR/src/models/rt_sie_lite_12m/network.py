from __future__ import annotations

import torch
from torch import nn

from .blocks import FastRestoreBlock, LiteMultiScaleRestoreBlock, ReconstructionHead
from .decoder import Decoder
from .encoder import Encoder


BLOCK_REGISTRY = {
    "lite_multiscale": LiteMultiScaleRestoreBlock,
    "fast": FastRestoreBlock,
}


class RTSIELite12M(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        stem_dim: int = 32,
        stage_dims: list[int] | tuple[int, int, int] = (32, 48, 64),
        block_counts: list[int] | tuple[int, int, int, int, int] = (2, 2, 3, 2, 2),
        residual_mode: str = "add",
        block_type: str = "lite_multiscale",
    ) -> None:
        super().__init__()
        dims = list(stage_dims)
        blocks = list(block_counts)
        if len(dims) != 3:
            raise ValueError("stage_dims must contain 3 entries")
        if len(blocks) != 5:
            raise ValueError("block_counts must contain 5 entries")
        if dims[0] != stem_dim:
            dims[0] = stem_dim
        if block_type not in BLOCK_REGISTRY:
            raise ValueError(f"Unsupported block_type: {block_type}")
        block_cls = BLOCK_REGISTRY[block_type]

        self.residual_mode = residual_mode
        self.stem = nn.Conv2d(in_channels, dims[0], kernel_size=3, padding=1)
        self.encoder = Encoder(dims, blocks, block_cls=block_cls)
        self.bottleneck = nn.Sequential(
            *[block_cls(dims[2]) for _ in range(blocks[2])]
        )
        self.decoder = Decoder(dims, blocks, block_cls=block_cls)
        self.head = ReconstructionHead(dims[0], out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.stem(x)
        x1, x2, x3 = self.encoder(x)
        x3 = self.bottleneck(x3)
        y = self.decoder(x1, x2, x3)
        y = self.head(y)
        if self.residual_mode == "add":
            return y + residual
        return y
