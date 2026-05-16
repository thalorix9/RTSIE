from __future__ import annotations

from dataclasses import dataclass
import random
import numpy as np
import torch


@dataclass
class TransformConfig:
    patch_size: int | None = 384
    random_crop: bool = True
    random_flip: bool = True
    random_rotate_90: bool = True
    normalize_mode: str = "zero_one"


class PairedRandomTransform:
    def __init__(self, config: TransformConfig) -> None:
        self.config = config

    def _ensure_min_size(self, image: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        patch_size = self.config.patch_size
        if patch_size is None:
            return image, target
        height, width = image.shape[:2]
        pad_h = max(0, patch_size - height)
        pad_w = max(0, patch_size - width)
        if pad_h == 0 and pad_w == 0:
            return image, target
        pad_spec = ((0, pad_h), (0, pad_w))
        if image.ndim == 3:
            pad_spec = ((0, pad_h), (0, pad_w), (0, 0))
        return (
            np.pad(image, pad_spec, mode="edge"),
            np.pad(target, pad_spec, mode="edge"),
        )

    def _to_tensor(self, array: np.ndarray) -> torch.Tensor:
        if array.ndim == 2:
            array = array[None, ...]
        else:
            array = np.transpose(array, (2, 0, 1))
        return torch.from_numpy(np.ascontiguousarray(array)).clone()

    def _random_crop(self, image: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        patch_size = self.config.patch_size
        if patch_size is None:
            return image, target
        if not self.config.random_crop:
            return self._center_crop(image, target)
        image, target = self._ensure_min_size(image, target)
        height, width = image.shape[:2]
        top = random.randint(0, height - patch_size)
        left = random.randint(0, width - patch_size)
        return (
            image[top : top + patch_size, left : left + patch_size],
            target[top : top + patch_size, left : left + patch_size],
        )

    def _center_crop(self, image: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        patch_size = self.config.patch_size
        if patch_size is None:
            return image, target
        image, target = self._ensure_min_size(image, target)
        height, width = image.shape[:2]
        top = (height - patch_size) // 2
        left = (width - patch_size) // 2
        return (
            image[top : top + patch_size, left : left + patch_size],
            target[top : top + patch_size, left : left + patch_size],
        )

    def _augment(self, image: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.config.random_flip and random.random() < 0.5:
            image = np.flip(image, axis=1)
            target = np.flip(target, axis=1)
        if self.config.random_flip and random.random() < 0.5:
            image = np.flip(image, axis=0)
            target = np.flip(target, axis=0)
        if self.config.random_rotate_90:
            k = random.randint(0, 3)
            image = np.rot90(image, k)
            target = np.rot90(target, k)
        return image.copy(), target.copy()

    def _normalize(self, array: np.ndarray) -> np.ndarray:
        if self.config.normalize_mode == "minus_one_one":
            return (array / 127.5) - 1.0
        return array / 255.0

    def __call__(self, image: np.ndarray, target: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        image, target = self._random_crop(image, target)
        image, target = self._augment(image, target)
        image = self._normalize(image.astype(np.float32))
        target = self._normalize(target.astype(np.float32))
        return (
            self._to_tensor(image),
            self._to_tensor(target),
        )


class PairedEvalTransform(PairedRandomTransform):
    def __call__(self, image: np.ndarray, target: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        image, target = self._center_crop(image, target)
        image = self._normalize(image.astype(np.float32))
        target = self._normalize(target.astype(np.float32))
        return (
            self._to_tensor(image),
            self._to_tensor(target),
        )
