from __future__ import annotations

import time
import torch


def _sync_if_needed(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_latency(
    model,
    sample: torch.Tensor,
    warmup: int = 20,
    runs: int = 100,
    amp: bool = False,
) -> dict:
    model.eval()
    device = sample.device
    autocast_enabled = bool(amp and device.type == "cuda")
    with torch.no_grad():
        for _ in range(warmup):
            with torch.autocast(device_type=device.type, enabled=autocast_enabled):
                _ = model(sample)
        _sync_if_needed(device)
        start = time.perf_counter()
        for _ in range(runs):
            with torch.autocast(device_type=device.type, enabled=autocast_enabled):
                _ = model(sample)
        _sync_if_needed(device)
        duration = time.perf_counter() - start
    avg_ms = (duration / runs) * 1000.0
    return {
        "device": str(device),
        "warmup": warmup,
        "runs": runs,
        "total_seconds": duration,
        "avg_milliseconds": avg_ms,
        "fps": 1000.0 / avg_ms if avg_ms > 0 else None,
    }
