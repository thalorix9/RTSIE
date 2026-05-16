from __future__ import annotations

import torch

from .merger import TileMerger
from .preprocess import load_image_as_tensor, tensor_to_image
from .tiling import compute_tiles, extract_tile


class SISRInferencePipeline:
    def __init__(
        self,
        model,
        tile_size: int = 1024,
        overlap: int = 128,
        tile_batch_size: int = 1,
        device: str = "cpu",
        image_mode: str = "RGB",
        normalize_mode: str = "zero_one",
        channels_last: bool = False,
    ) -> None:
        if tile_batch_size < 1:
            raise ValueError("tile_batch_size must be >= 1")
        self.model = model.to(device)
        self.model.eval()
        self.tile_size = tile_size
        self.overlap = overlap
        self.tile_batch_size = tile_batch_size
        self.device = device
        self.image_mode = image_mode
        self.normalize_mode = normalize_mode
        self.channels_last = channels_last

    def _to_device(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        if self.channels_last and x.ndim == 4:
            x = x.to(memory_format=torch.channels_last)
        return x

    @torch.no_grad()
    def infer_tensor(self, x: torch.Tensor) -> torch.Tensor:
        x = self._to_device(x)
        _, _, height, width = x.shape
        if max(height, width) <= self.tile_size:
            return self.model(x)

        tiles = compute_tiles(height, width, self.tile_size, self.overlap)
        batch_size = x.size(0)
        merger: TileMerger | None = None
        for start in range(0, len(tiles), self.tile_batch_size):
            tile_batch = tiles[start : start + self.tile_batch_size]
            tile_input = torch.cat([extract_tile(x, tile) for tile in tile_batch], dim=0)
            if self.channels_last:
                tile_input = tile_input.to(memory_format=torch.channels_last)
            tile_output = self.model(tile_input)
            if merger is None:
                merger = TileMerger(batch_size, tile_output.size(1), height, width, tile_output.device, x.dtype)
            for index, tile in enumerate(tile_batch):
                tile_start = index * batch_size
                tile_end = tile_start + batch_size
                merger.append(tile_output[tile_start:tile_end], tile)
        if merger is None:
            raise RuntimeError("No tiles were produced for inference")
        return merger.merge()

    @torch.no_grad()
    def infer_image(self, image_path: str):
        tensor = load_image_as_tensor(
            image_path,
            image_mode=self.image_mode,
            normalize_mode=self.normalize_mode,
        )
        output = self.infer_tensor(tensor)
        return tensor_to_image(output, image_mode=self.image_mode)
