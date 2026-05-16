from __future__ import annotations

from collections.abc import Iterable
import math

from torch.utils.data import WeightedRandomSampler

from .parser import SingleImageSample


def build_sample_weights(records: Iterable[SingleImageSample], strength: float = 1.0) -> list[float]:
    weights: list[float] = []
    for record in records:
        level_weight = 1.0 + float(record.level)
        clarity_weight = 1.0 / max(record.clarity_score, 1e-3)
        hard_weight = level_weight * math.sqrt(clarity_weight)
        blended = (1.0 - strength) * 1.0 + strength * hard_weight
        weights.append(blended)
    return weights


def build_weighted_sampler(records: Iterable[SingleImageSample], strength: float = 1.0) -> WeightedRandomSampler:
    records = list(records)
    weights = build_sample_weights(records, strength=strength)
    return WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)
