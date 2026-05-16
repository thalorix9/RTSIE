from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class ReviewThresholds:
    ignore_ratio_warn: float = 0.25
    ignore_ratio_reject: float = 0.40

    confidence_mean_warn: float = 0.008
    confidence_mean_reject: float = 0.003

    confidence_std_warn: float = 0.22
    confidence_std_reject: float = 0.30

    artifact_score_warn: float = 0.18
    artifact_score_reject: float = 0.30

    artifact_ratio_warn: float = 0.14
    artifact_ratio_reject: float = 0.24

    overlap_ratio_warn: float = 0.06
    overlap_ratio_reject: float = 0.12

    structure_loss_warn: float = 0.12
    structure_loss_reject: float = 0.22

    structure_loss_ratio_warn: float = 0.08
    structure_loss_ratio_reject: float = 0.16

    structure_preservation_warn: float = 0.82
    structure_preservation_reject: float = 0.68

    min_num_images: int = 2


def safe_get(d: dict, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def compute_penalty(value: float, warn_thr: float, reject_thr: float, reverse: bool = False) -> tuple[int, str | None]:
    if value is None:
        return 0, None

    if reverse:
        if value <= reject_thr:
            return 35, "reject"
        if value <= warn_thr:
            return 18, "warning"
        return 0, None

    if value >= reject_thr:
        return 35, "reject"
    if value >= warn_thr:
        return 18, "warning"
    return 0, None


def review_sample(
    meta: dict,
    artifact_info: dict | None = None,
    thresholds: ReviewThresholds | None = None,
) -> dict[str, Any]:
    if thresholds is None:
        thresholds = ReviewThresholds()

    reasons: list[str] = []
    penalties = 0
    hard_reject = False

    num_images = safe_get(meta, "num_images", default=None)
    ignore_ratio = safe_get(meta, "ignore_ratio", default=None)
    conf_mean = safe_get(meta, "confidence_summary", "mean", default=None)
    conf_std = safe_get(meta, "confidence_summary", "std", default=None)
    primary_method = safe_get(meta, "primary_method", default=None)
    uncertainty_mode = safe_get(meta, "uncertainty_mode", default=None)

    artifact_score = None
    artifact_ratio = None
    overlap_ratio = None
    structure_loss_score = None
    structure_loss_ratio = None
    structure_preservation_score = None

    if artifact_info is not None:
        artifact_score = artifact_info.get("artifact_score")
        artifact_ratio = safe_get(artifact_info, "artifact_mask_summary", "positive_ratio", default=None)
        overlap_ratio = safe_get(artifact_info, "overlap_mask_summary", "positive_ratio", default=None)
        structure_loss_score = artifact_info.get("structure_loss_score")
        structure_loss_ratio = safe_get(artifact_info, "structure_loss_mask_summary", "positive_ratio", default=None)
        structure_preservation_score = artifact_info.get("structure_preservation_score")

    if num_images is not None and num_images < thresholds.min_num_images:
        hard_reject = True
        reasons.append(f"num_images={num_images} < {thresholds.min_num_images}")

    for value, warn_thr, reject_thr, reverse, label in (
        (ignore_ratio, thresholds.ignore_ratio_warn, thresholds.ignore_ratio_reject, False, "ignore_ratio"),
        (conf_mean, thresholds.confidence_mean_warn, thresholds.confidence_mean_reject, True, "confidence_mean"),
        (conf_std, thresholds.confidence_std_warn, thresholds.confidence_std_reject, False, "confidence_std"),
        (artifact_score, thresholds.artifact_score_warn, thresholds.artifact_score_reject, False, "artifact_score"),
        (artifact_ratio, thresholds.artifact_ratio_warn, thresholds.artifact_ratio_reject, False, "artifact_ratio"),
        (overlap_ratio, thresholds.overlap_ratio_warn, thresholds.overlap_ratio_reject, False, "overlap_ratio"),
        (structure_loss_score, thresholds.structure_loss_warn, thresholds.structure_loss_reject, False, "structure_loss_score"),
        (structure_loss_ratio, thresholds.structure_loss_ratio_warn, thresholds.structure_loss_ratio_reject, False, "structure_loss_ratio"),
        (structure_preservation_score, thresholds.structure_preservation_warn, thresholds.structure_preservation_reject, True, "structure_preservation_score"),
    ):
        penalty, level = compute_penalty(value, warn_thr, reject_thr, reverse=reverse)
        penalties += penalty
        if level is not None:
            reasons.append(f"{label}={value:.4f} ({level})")

    if primary_method is None:
        penalties += 10
        reasons.append("primary_method missing")
    if uncertainty_mode is None:
        penalties += 6
        reasons.append("uncertainty_mode missing")

    review_score = max(0, 100 - penalties)
    if hard_reject:
        review_status = "reject"
    elif review_score < 55:
        review_status = "reject"
    elif review_score < 80:
        review_status = "warning"
    else:
        review_status = "pass"

    return {
        "review_status": review_status,
        "review_score": int(review_score),
        "reasons": reasons,
        "metrics": {
            "num_images": num_images,
            "ignore_ratio": ignore_ratio,
            "confidence_mean": conf_mean,
            "confidence_std": conf_std,
            "artifact_score": artifact_score,
            "artifact_ratio": artifact_ratio,
            "overlap_ratio": overlap_ratio,
            "structure_loss_score": structure_loss_score,
            "structure_loss_ratio": structure_loss_ratio,
            "structure_preservation_score": structure_preservation_score,
            "primary_method": primary_method,
            "uncertainty_mode": uncertainty_mode,
        },
        "thresholds": asdict(thresholds),
    }
