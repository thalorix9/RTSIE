from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Iterable
import json

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from .parser import SingleImageSample
from .transforms import PairedEvalTransform, PairedRandomTransform, TransformConfig


def load_records(index_path: str | Path) -> list[SingleImageSample]:
    with open(index_path, "r", encoding="utf-8") as handle:
        rows = json.load(handle)
    return [SingleImageSample(**row) for row in rows]


def read_image(path: str | Path, image_mode: str = "RGB") -> np.ndarray:
    image = Image.open(path)
    image = image.convert(image_mode)
    return np.asarray(image)


def align_image_pair(image: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    common_height = min(image.shape[0], target.shape[0])
    common_width = min(image.shape[1], target.shape[1])
    return (
        image[:common_height, :common_width],
        target[:common_height, :common_width],
    )


class SISRDataset(Dataset):
    def __init__(
        self,
        records: Iterable[SingleImageSample],
        patch_size: int | None = 384,
        training: bool = True,
        image_mode: str = "RGB",
        normalize_mode: str = "zero_one",
        random_crop: bool = True,
        random_flip: bool = True,
        random_rotate_90: bool = True,
    ) -> None:
        self.records = list(records)
        config = TransformConfig(
            patch_size=patch_size,
            random_crop=random_crop,
            random_flip=random_flip if training else False,
            random_rotate_90=random_rotate_90 if training else False,
            normalize_mode=normalize_mode,
        )
        self.transform = PairedRandomTransform(config) if training else PairedEvalTransform(config)
        self.image_mode = image_mode

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        image = read_image(record.image_path, self.image_mode)
        target = read_image(record.gt_path, self.image_mode)
        image, target = align_image_pair(image, target)
        input_tensor, target_tensor = self.transform(image, target)
        return {
            "input": input_tensor,
            "target": target_tensor,
            "sample_id": record.sample_id,
            "image_name": record.image_name,
            "level": record.level,
            "clarity_score": record.clarity_score,
            "meta": asdict(record),
        }


def filter_records(
    records: Iterable[SingleImageSample],
    dataset_name: str | None = None,
    sample_ids: set[str] | None = None,
) -> list[SingleImageSample]:
    filtered: list[SingleImageSample] = []
    for record in records:
        if dataset_name is not None and record.dataset_name != dataset_name:
            continue
        if sample_ids is not None and record.sample_id not in sample_ids:
            continue
        filtered.append(record)
    return filtered
