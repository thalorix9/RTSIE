from __future__ import annotations

import torch

from metrics.psnr import compute_psnr
from metrics.pathology_fidelity import compute_pathology_feature_fidelity
from metrics.ssim import compute_ssim


def evaluate(model, dataloader, device: str = "cpu", max_batches: int | None = None) -> dict:
    model.eval()
    psnr_values: list[float] = []
    ssim_values: list[float] = []
    pff_values: list[float] = []
    edge_values: list[float] = []
    texture_values: list[float] = []
    contrast_values: list[float] = []
    with torch.no_grad():
        for batch_index, batch in enumerate(dataloader, start=1):
            inputs = batch["input"].to(device)
            targets = batch["target"].to(device)
            predictions = model(inputs)
            psnr_values.append(compute_psnr(predictions, targets))
            ssim_values.append(compute_ssim(predictions, targets))
            pff = compute_pathology_feature_fidelity(predictions, targets, return_components=True)
            pff_values.append(pff["pathology_feature_fidelity"])
            edge_values.append(pff["edge_fidelity"])
            texture_values.append(pff["texture_fidelity"])
            contrast_values.append(pff["contrast_fidelity"])
            if max_batches is not None and batch_index >= max_batches:
                break
    count = max(len(psnr_values), 1)
    return {
        "psnr": sum(psnr_values) / count,
        "ssim": sum(ssim_values) / count,
        "pathology_feature_fidelity": sum(pff_values) / count,
        "edge_fidelity": sum(edge_values) / count,
        "texture_fidelity": sum(texture_values) / count,
        "contrast_fidelity": sum(contrast_values) / count,
    }
