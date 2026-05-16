from __future__ import annotations

import json
import random
from pathlib import Path

import torch


def load_valid_sample_ids(validation_report_path: str | Path | None) -> set[str] | None:
    if validation_report_path is None:
        return None
    rows = json.loads(Path(validation_report_path).read_text(encoding="utf-8"))
    return {row["sample_id"] for row in rows if row.get("valid")}


def make_split(sample_ids: list[str], train_ratio: float, val_ratio: float, seed: int) -> dict:
    rng = random.Random(seed)
    sample_ids = list(sample_ids)
    rng.shuffle(sample_ids)
    train_cut = int(len(sample_ids) * train_ratio)
    val_cut = train_cut + int(len(sample_ids) * val_ratio)
    return {
        "train": sample_ids[:train_cut],
        "val": sample_ids[train_cut:val_cut],
        "test": sample_ids[val_cut:],
    }


def move_optimizer_state_to_device(optimizer: torch.optim.Optimizer, device: str) -> None:
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if torch.is_tensor(value):
                state[key] = value.to(device)


def resolve_image_mode(model_cfg: dict, data_cfg: dict) -> str:
    in_channels = int(model_cfg.get("in_channels", 3))
    if in_channels == 1:
        return "L"
    return str(data_cfg.get("image_mode", "RGB"))


def resolve_normalize_mode(data_cfg: dict) -> str:
    return str(data_cfg.get("normalization_mode", "zero_one"))


def configure_cuda_runtime(device: str, matmul_precision: str, cudnn_benchmark: bool) -> None:
    if not device.startswith("cuda"):
        return
    torch.set_float32_matmul_precision(matmul_precision)
    torch.backends.cudnn.benchmark = bool(cudnn_benchmark)
