from __future__ import annotations

from contextlib import nullcontext
import torch


def get_autocast(device_type: str, enabled: bool):
    if enabled and device_type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def get_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled and torch.cuda.is_available())
    return torch.cuda.amp.GradScaler(enabled=enabled and torch.cuda.is_available())
