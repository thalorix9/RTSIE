from __future__ import annotations

import torch

from .tiling import Tile


def make_weight_window(height: int, width: int, device, dtype) -> torch.Tensor:
    wy = torch.hann_window(height, periodic=False, device=device, dtype=dtype).clamp_min(1e-3)
    wx = torch.hann_window(width, periodic=False, device=device, dtype=dtype).clamp_min(1e-3)
    return (wy[:, None] * wx[None, :]).unsqueeze(0).unsqueeze(0)


class TileMerger:
    def __init__(self, batch: int, channels: int, height: int, width: int, device, dtype) -> None:
        self.output = torch.zeros((batch, channels, height, width), device=device, dtype=dtype)
        self.weight = torch.zeros((batch, channels, height, width), device=device, dtype=dtype)

    def append(self, tile_output: torch.Tensor, tile: Tile) -> None:
        window = make_weight_window(tile_output.size(-2), tile_output.size(-1), tile_output.device, tile_output.dtype)
        self.output[..., tile.top : tile.bottom, tile.left : tile.right] += tile_output * window
        self.weight[..., tile.top : tile.bottom, tile.left : tile.right] += window

    def merge(self) -> torch.Tensor:
        return self.output / self.weight.clamp_min(1e-6)

