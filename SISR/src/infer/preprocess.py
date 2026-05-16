from __future__ import annotations

import numpy as np
from PIL import Image
import torch


def load_image_as_tensor(path: str, image_mode: str = "RGB", normalize_mode: str = "zero_one") -> torch.Tensor:
    image = Image.open(path).convert(image_mode)
    array = np.asarray(image, dtype=np.float32)
    if normalize_mode == "minus_one_one":
        array = (array / 127.5) - 1.0
    else:
        array = array / 255.0
    if array.ndim == 2:
        array = array[None, ...]
    else:
        array = np.transpose(array, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(array)).unsqueeze(0)


def tensor_to_image(tensor: torch.Tensor, image_mode: str = "RGB") -> Image.Image:
    tensor = tensor.detach().cpu().clamp(0.0, 1.0)
    array = tensor.squeeze(0).numpy()
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    elif array.ndim == 3:
        array = np.transpose(array, (1, 2, 0))
    array = (array * 255.0).round().astype("uint8")
    return Image.fromarray(array, mode=image_mode)
