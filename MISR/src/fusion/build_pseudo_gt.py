from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np

from qc.confidence import (
    normalize_confidence_map,
    refine_ignore_mask,
    summarize_confidence,
)


def choose_primary_method(
    candidates: Dict[str, np.ndarray],
    preferred_order: list[str] | None = None,
) -> Tuple[str, np.ndarray]:
    if not candidates:
        raise ValueError("No fusion candidates found.")

    if preferred_order is None:
        preferred_order = ["confidence_guided_pyramid"]

    for name in preferred_order:
        if name in candidates:
            return name, candidates[name]

    first_key = list(candidates.keys())[0]
    return first_key, candidates[first_key]


def finite_percentile(x: np.ndarray, percentile: float, default: float = 0.0) -> float:
    arr = np.asarray(x, dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return float(default)
    return float(np.percentile(finite, percentile))


def clip_unit_map(x: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0).astype(np.float32)


def summarize_float_map(x: np.ndarray) -> dict:
    arr = np.asarray(x, dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {
            "mean": 0.0,
            "std": 0.0,
            "p10": 0.0,
            "p50": 0.0,
            "p90": 0.0,
        }
    return {
        "mean": float(finite.mean()),
        "std": float(finite.std()),
        "p10": float(np.percentile(finite, 10)),
        "p50": float(np.percentile(finite, 50)),
        "p90": float(np.percentile(finite, 90)),
    }


def build_decision_boundary_support_map(
    decision_map: np.ndarray | None,
    dilate_ksize: int = 5,
    blur_ksize: int = 9,
) -> np.ndarray | None:
    if decision_map is None:
        return None

    decision_map = np.asarray(decision_map, dtype=np.int32)
    boundary = np.zeros_like(decision_map, dtype=np.uint8)
    boundary[:-1, :] |= (decision_map[:-1, :] != decision_map[1:, :]).astype(np.uint8) * 255
    boundary[:, :-1] |= (decision_map[:, :-1] != decision_map[:, 1:]).astype(np.uint8) * 255

    if dilate_ksize and dilate_ksize > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_ksize, dilate_ksize))
        boundary = cv2.dilate(boundary, kernel, iterations=1)

    support = boundary.astype(np.float32) / 255.0
    if blur_ksize and blur_ksize > 1:
        support = cv2.GaussianBlur(support, (blur_ksize, blur_ksize), 0)
    max_v = float(np.max(support))
    if max_v > 1e-8:
        support = support / max_v
    return clip_unit_map(support)


def build_weight_uncertainty_components(
    weight_maps: dict | None,
    decision_map: np.ndarray | None,
    reference_shape: tuple[int, int],
) -> tuple[dict[str, np.ndarray], dict]:
    zeros = np.zeros(reference_shape, dtype=np.float32)
    if not weight_maps:
        return {
            "selected_weight_risk": zeros,
            "entropy_risk": zeros,
            "margin_risk": zeros,
            "dominant_mismatch_risk": zeros,
            "boundary_support": zeros,
        }, {
            "weight_maps_available": False,
        }

    selected_weight_map = np.asarray(weight_maps.get("selected_weight_map"), dtype=np.float32)
    weight_entropy_map = np.asarray(weight_maps.get("weight_entropy_map"), dtype=np.float32)
    weight_margin_map = np.asarray(weight_maps.get("weight_margin_map"), dtype=np.float32)
    dominant_index_map = weight_maps.get("dominant_index_map")

    if (
        selected_weight_map.shape != reference_shape
        or weight_entropy_map.shape != reference_shape
        or weight_margin_map.shape != reference_shape
    ):
        return {
            "selected_weight_risk": zeros,
            "entropy_risk": zeros,
            "margin_risk": zeros,
            "dominant_mismatch_risk": zeros,
            "boundary_support": zeros,
        }, {
            "weight_maps_available": False,
            "shape_mismatch": True,
        }

    selected_weight_risk = clip_unit_map(1.0 - selected_weight_map)
    entropy_risk = clip_unit_map(weight_entropy_map)
    margin_risk = clip_unit_map(1.0 - weight_margin_map)
    boundary_support = build_decision_boundary_support_map(decision_map)
    if boundary_support is None:
        boundary_support = np.zeros_like(selected_weight_risk, dtype=np.float32)

    dominant_mismatch_risk = np.zeros_like(selected_weight_risk, dtype=np.float32)
    if dominant_index_map is not None and decision_map is not None:
        dominant_index_map = np.asarray(dominant_index_map)
        if dominant_index_map.shape == decision_map.shape:
            dominant_mismatch_risk = (
                dominant_index_map.astype(np.int32) != decision_map.astype(np.int32)
            ).astype(np.float32)

    components = {
        "selected_weight_risk": selected_weight_risk,
        "entropy_risk": entropy_risk,
        "margin_risk": margin_risk,
        "dominant_mismatch_risk": dominant_mismatch_risk,
        "boundary_support": boundary_support,
    }
    summary = {
        "weight_maps_available": True,
        "selected_weight_risk": summarize_float_map(selected_weight_risk),
        "entropy_risk": summarize_float_map(entropy_risk),
        "margin_risk": summarize_float_map(margin_risk),
        "boundary_support": summarize_float_map(boundary_support),
        "dominant_mismatch_ratio": float(np.mean(dominant_mismatch_risk > 0)),
    }
    return components, summary


def build_pseudo_gt(
    candidates: Dict[str, np.ndarray],
    confidence_map: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    primary_name, pseudo_gt = choose_primary_method(candidates)
    meta = {
        "primary_method": primary_name,
        "candidate_names": list(candidates.keys()),
        "candidate_count": len(candidates),
        "uncertainty_mode": "disabled",
        "weight_maps_available": False,
    }
    if confidence_map is not None:
        meta["confidence_summary"] = summarize_confidence(confidence_map)
    return pseudo_gt, meta


def build_pseudo_gt_and_mask(
    candidates: Dict[str, np.ndarray],
    confidence_map: np.ndarray,
    decision_map: np.ndarray | None = None,
    weight_maps: dict | None = None,
    uncertainty_risk_percentile: float = 78.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    pseudo_gt, meta = build_pseudo_gt(
        candidates=candidates,
        confidence_map=confidence_map,
    )
    confidence_norm = normalize_confidence_map(confidence_map)
    confidence_risk = clip_unit_map(1.0 - confidence_norm)

    weight_components, weight_summary = build_weight_uncertainty_components(
        weight_maps=weight_maps,
        decision_map=decision_map,
        reference_shape=confidence_risk.shape,
    )
    selected_weight_risk = weight_components["selected_weight_risk"]
    entropy_risk = weight_components["entropy_risk"]
    margin_risk = weight_components["margin_risk"]
    dominant_mismatch_risk = weight_components["dominant_mismatch_risk"]
    boundary_support = weight_components["boundary_support"]

    base_uncertainty_risk = (
        0.42 * confidence_risk
        + 0.18 * selected_weight_risk
        + 0.18 * entropy_risk
        + 0.14 * margin_risk
        + 0.08 * dominant_mismatch_risk
    ).astype(np.float32)
    guided_uncertainty_risk = (
        base_uncertainty_risk * (0.60 + 0.40 * boundary_support)
    ).astype(np.float32)
    guided_uncertainty_risk = cv2.GaussianBlur(guided_uncertainty_risk, (9, 9), 0)

    risk_threshold = finite_percentile(
        guided_uncertainty_risk,
        uncertainty_risk_percentile,
        default=1.0,
    )
    ignore_mask = (guided_uncertainty_risk >= risk_threshold).astype(np.uint8) * 255
    ignore_mask = refine_ignore_mask(
        ignore_mask,
        median_ksize=5,
        morph_kernel_size=5,
        min_component_area=256,
    )

    ignore_components = {
        "confidence_risk_mean": float(confidence_risk.mean()),
        "selected_weight_risk_mean": float(selected_weight_risk.mean()),
        "entropy_risk_mean": float(entropy_risk.mean()),
        "margin_risk_mean": float(margin_risk.mean()),
        "dominant_mismatch_ratio": float(np.mean(dominant_mismatch_risk > 0)),
        "boundary_support_mean": float(boundary_support.mean()),
    }

    meta.update(
        {
            "uncertainty_mode": "single_candidate_continuous_risk_map",
            "ignore_components": ignore_components,
            "weight_uncertainty_summary": weight_summary,
            "uncertainty_risk_percentile": uncertainty_risk_percentile,
            "uncertainty_risk_threshold": float(risk_threshold),
            "uncertainty_risk_summary": summarize_float_map(guided_uncertainty_risk),
            "uncertainty_risk_guidance": {
                "boundary_guided": decision_map is not None,
                "gaussian_blur_ksize": 9,
                "min_component_area": 256,
            },
            "ignore_ratio": float((ignore_mask > 0).mean()),
            "weight_maps_available": bool(weight_maps),
        }
    )

    return pseudo_gt, ignore_mask, meta
