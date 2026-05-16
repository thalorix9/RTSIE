from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from typing import Iterable

from .parser import SingleImageSample, load_meta


QUALITY_METRICS = {
    "confidence_summary.mean": "high",
    "fusion_weight_stats.weight_margin_mean": "high",
    "fusion_weight_stats.weight_entropy_mean": "low",
    "ignore_components.confidence_risk_mean": "low",
    "ignore_components.selected_weight_risk_mean": "low",
    "ignore_components.entropy_risk_mean": "low",
    "ignore_components.margin_risk_mean": "low",
}


@dataclass
class RegionQuality:
    sample_id: str
    meta_path: str
    score: float
    num_components: int
    metrics: dict[str, float]
    ranks: dict[str, float]


def _extract_nested(meta: dict, dotted_key: str):
    value = meta
    for part in dotted_key.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _percentile_rank(value: float, population: list[float]) -> float:
    if not population:
        return 0.0
    if len(population) == 1:
        return 1.0
    index = bisect_left(population, value)
    return index / (len(population) - 1)


def build_region_quality_map(records: Iterable[SingleImageSample]) -> dict[str, RegionQuality]:
    unique_records: dict[str, SingleImageSample] = {}
    for record in records:
        unique_records.setdefault(record.sample_id, record)

    raw_metrics: dict[str, dict[str, float]] = {}
    metric_populations: dict[str, list[float]] = {metric: [] for metric in QUALITY_METRICS}

    for sample_id, record in unique_records.items():
        meta = load_meta(record.meta_path)
        metrics: dict[str, float] = {}
        for metric_name in QUALITY_METRICS:
            value = _extract_nested(meta, metric_name)
            if value is None:
                continue
            numeric = float(value)
            metrics[metric_name] = numeric
            metric_populations[metric_name].append(numeric)
        raw_metrics[sample_id] = metrics

    for metric_name, values in metric_populations.items():
        values.sort()

    quality_map: dict[str, RegionQuality] = {}
    for sample_id, record in unique_records.items():
        metrics = raw_metrics.get(sample_id, {})
        ranks: dict[str, float] = {}
        for metric_name, value in metrics.items():
            rank = _percentile_rank(value, metric_populations[metric_name])
            if QUALITY_METRICS[metric_name] == "low":
                rank = 1.0 - rank
            ranks[metric_name] = rank
        if ranks:
            score = sum(ranks.values()) / len(ranks)
        else:
            score = 0.0
        quality_map[sample_id] = RegionQuality(
            sample_id=sample_id,
            meta_path=record.meta_path,
            score=score,
            num_components=len(ranks),
            metrics=metrics,
            ranks=ranks,
        )
    return quality_map


def select_top_quality_sample_ids(
    quality_map: dict[str, RegionQuality],
    sample_ids: Iterable[str],
    top_fraction: float = 0.4,
    min_components: int = 1,
) -> set[str]:
    candidates = [
        quality_map[sample_id]
        for sample_id in sample_ids
        if sample_id in quality_map and quality_map[sample_id].num_components >= min_components
    ]
    if not candidates:
        return set()
    candidates.sort(key=lambda item: (item.score, item.num_components), reverse=True)
    keep_count = max(1, int(len(candidates) * top_fraction))
    return {item.sample_id for item in candidates[:keep_count]}
