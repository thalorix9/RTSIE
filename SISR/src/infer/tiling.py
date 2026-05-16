from __future__ import annotations

from dataclasses import dataclass
import torch


@dataclass
class Tile:
    top: int
    left: int
    bottom: int
    right: int


def compute_tiles(height: int, width: int, tile_size: int, overlap: int) -> list[Tile]:
    stride = max(tile_size - overlap, 1)
    tops = list(range(0, max(height - tile_size, 0) + 1, stride))
    lefts = list(range(0, max(width - tile_size, 0) + 1, stride))
    if not tops or tops[-1] != max(height - tile_size, 0):
        tops.append(max(height - tile_size, 0))
    if not lefts or lefts[-1] != max(width - tile_size, 0):
        lefts.append(max(width - tile_size, 0))
    return [
        Tile(top=top, left=left, bottom=min(top + tile_size, height), right=min(left + tile_size, width))
        for top in tops
        for left in lefts
    ]


def extract_tile(x: torch.Tensor, tile: Tile) -> torch.Tensor:
    return x[..., tile.top : tile.bottom, tile.left : tile.right]

