from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np

from focus.tenengrad import tenengrad_map
from qc.artifact_check import build_selected_reference_image, ensure_gray_uint8


def _resize_longest_side(img: np.ndarray, max_dim: int = 1024) -> np.ndarray:
    if max_dim <= 0:
        return img
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return img
    scale = float(max_dim) / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _clip01(x: float) -> float:
    return float(np.clip(x, 0.0, 1.0))


def _relative_difference(a: float, b: float, eps: float = 1e-8) -> float:
    return float(abs(a - b) / (abs(a) + abs(b) + eps))


def _summary_vs_sources(fused_value: float, source_values: list[float]) -> dict:
    src = [float(v) for v in source_values]
    source_mean = float(np.mean(src)) if src else 0.0
    source_max = float(np.max(src)) if src else 0.0
    return {
        "fused": float(fused_value),
        "source_mean": source_mean,
        "source_max": source_max,
        "fused_minus_source_mean": float(fused_value - source_mean),
        "fused_to_source_max_ratio": float(fused_value / max(source_max, 1e-8)),
    }


def _shannon_entropy(gray: np.ndarray) -> float:
    hist = np.bincount(gray.reshape(-1), minlength=256).astype(np.float64)
    prob = hist / max(float(hist.sum()), 1.0)
    prob = prob[prob > 0]
    if prob.size == 0:
        return 0.0
    return float(-np.sum(prob * np.log2(prob)))


def _spatial_frequency(gray: np.ndarray) -> float:
    gray_f32 = gray.astype(np.float32)
    row_diff = gray_f32[:, 1:] - gray_f32[:, :-1]
    col_diff = gray_f32[1:, :] - gray_f32[:-1, :]
    rf = np.sqrt(np.mean(np.square(row_diff))) if row_diff.size else 0.0
    cf = np.sqrt(np.mean(np.square(col_diff))) if col_diff.size else 0.0
    return float(np.sqrt(rf * rf + cf * cf))


def _laplacian_variance(gray: np.ndarray) -> float:
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    return float(np.var(lap))


def _tenengrad_score(gray: np.ndarray) -> float:
    return float(np.mean(tenengrad_map(gray, ksize=3, smooth_ksize=5)))


def _local_high_frequency_energy(gray: np.ndarray, sigma: float = 1.5) -> float:
    gray_f32 = gray.astype(np.float32)
    low = cv2.GaussianBlur(gray_f32, (0, 0), sigmaX=sigma, sigmaY=sigma)
    high = gray_f32 - low
    return float(np.mean(np.square(high)))


def _mutual_information(gray_a: np.ndarray, gray_b: np.ndarray, bins: int = 64) -> float:
    hist_2d, _, _ = np.histogram2d(
        gray_a.reshape(-1),
        gray_b.reshape(-1),
        bins=bins,
        range=[[0, 256], [0, 256]],
    )
    pxy = hist_2d.astype(np.float64)
    pxy_sum = float(pxy.sum())
    if pxy_sum <= 0:
        return 0.0
    pxy /= pxy_sum
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    denom = px @ py
    mask = pxy > 0
    return float(np.sum(pxy[mask] * np.log2(pxy[mask] / np.clip(denom[mask], 1e-12, None))))


def _gaussian_local_stats(img: np.ndarray, kernel_size: int = 7) -> tuple[np.ndarray, np.ndarray]:
    mu = cv2.GaussianBlur(img, (kernel_size, kernel_size), 1.5)
    sigma_sq = cv2.GaussianBlur(img * img, (kernel_size, kernel_size), 1.5) - mu * mu
    return mu, np.maximum(sigma_sq, 0.0)


def _vifp_pair(ref_gray: np.ndarray, dist_gray: np.ndarray, sigma_nsq: float = 2.0) -> float:
    ref = ref_gray.astype(np.float32)
    dist = dist_gray.astype(np.float32)
    num = 0.0
    den = 0.0

    for scale in range(4):
        if scale > 0:
            ref = cv2.GaussianBlur(ref, (5, 5), 1.0)[::2, ::2]
            dist = cv2.GaussianBlur(dist, (5, 5), 1.0)[::2, ::2]
        if min(ref.shape[:2]) < 8 or min(dist.shape[:2]) < 8:
            break

        mu_ref, sigma_ref_sq = _gaussian_local_stats(ref)
        mu_dist, sigma_dist_sq = _gaussian_local_stats(dist)
        sigma_ref_dist = cv2.GaussianBlur(ref * dist, (7, 7), 1.5) - mu_ref * mu_dist

        g = sigma_ref_dist / (sigma_ref_sq + 1e-8)
        sv_sq = sigma_dist_sq - g * sigma_ref_dist

        g = np.where(sigma_ref_sq < 1e-8, 0.0, g)
        sv_sq = np.where(sigma_ref_sq < 1e-8, sigma_dist_sq, sv_sq)

        g = np.where(sigma_dist_sq < 1e-8, 0.0, g)
        sv_sq = np.where(sigma_dist_sq < 1e-8, 0.0, sv_sq)

        g = np.maximum(g, 0.0)
        sv_sq = np.maximum(sv_sq, 1e-8)

        num += float(np.sum(np.log1p((g * g) * sigma_ref_sq / (sv_sq + sigma_nsq))))
        den += float(np.sum(np.log1p(sigma_ref_sq / sigma_nsq)))

    if den <= 1e-8:
        return 0.0
    return float(num / den)


def _sobel_mag_angle(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gray_f32 = gray.astype(np.float32)
    gx = cv2.Sobel(gray_f32, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f32, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy).astype(np.float32)
    ang = np.arctan2(gy, gx).astype(np.float32)
    return mag, ang


def _qabf_pair(src_gray: np.ndarray, fused_gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tg = 0.9994
    kg = -15.0
    dg = 0.5
    ta = 0.9879
    ka = -22.0
    da = 0.8

    src_mag, src_ang = _sobel_mag_angle(src_gray)
    fused_mag, fused_ang = _sobel_mag_angle(fused_gray)

    strength_ratio = np.minimum(src_mag, fused_mag) / (np.maximum(src_mag, fused_mag) + 1e-8)
    angle_diff = np.abs(src_ang - fused_ang)
    angle_diff = np.where(angle_diff > np.pi, 2.0 * np.pi - angle_diff, angle_diff)
    angle_diff = np.where(angle_diff > (np.pi / 2.0), np.pi - angle_diff, angle_diff)
    orientation_similarity = 1.0 - angle_diff / (np.pi / 2.0 + 1e-8)
    orientation_similarity = np.clip(orientation_similarity, 0.0, 1.0)

    qg = tg / (1.0 + np.exp(kg * (strength_ratio - dg)))
    qa = ta / (1.0 + np.exp(ka * (orientation_similarity - da)))
    q = (qg * qa).astype(np.float32)
    weights = src_mag.astype(np.float32)
    return q, weights


def _qabf_multi(source_grays: Iterable[np.ndarray], fused_gray: np.ndarray) -> float:
    numerator = 0.0
    denominator = 0.0
    for src_gray in source_grays:
        q, w = _qabf_pair(src_gray, fused_gray)
        numerator += float(np.sum(q * w))
        denominator += float(np.sum(w))
    if denominator <= 1e-8:
        return 0.0
    return float(numerator / denominator)


def _psnr(reference: np.ndarray, target: np.ndarray) -> float:
    ref = reference.astype(np.float64)
    tgt = target.astype(np.float64)
    mse = float(np.mean(np.square(ref - tgt)))
    if mse <= 1e-12:
        return 99.0
    return float(20.0 * np.log10(255.0 / np.sqrt(mse)))


def _ssim_gray(gray_a: np.ndarray, gray_b: np.ndarray) -> float:
    img1 = gray_a.astype(np.float64)
    img2 = gray_b.astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu1 = cv2.GaussianBlur(img1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(img2, (11, 11), 1.5)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(img1 * img1, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(img2 * img2, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(img1 * img2, (11, 11), 1.5) - mu1_mu2

    numerator = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = numerator / (denominator + 1e-12)
    return float(np.mean(ssim_map))


def _ssim_color(img_a: np.ndarray, img_b: np.ndarray) -> float:
    if img_a.ndim == 2 or img_b.ndim == 2:
        return _ssim_gray(ensure_gray_uint8(img_a), ensure_gray_uint8(img_b))
    scores = [_ssim_gray(img_a[..., c], img_b[..., c]) for c in range(img_a.shape[2])]
    return float(np.mean(scores))


def _nuclei_like_mask(img: np.ndarray) -> np.ndarray:
    gray = ensure_gray_uint8(img)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((binary > 0).astype(np.uint8), 8)
    filtered = np.zeros_like(binary, dtype=np.uint8)
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if 12 <= area <= 6000:
            filtered[labels == label] = 255
    return filtered


def _component_shape_stats(mask: np.ndarray) -> dict:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    areas: list[float] = []
    circularities: list[float] = []
    aspect_ratios: list[float] = []

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area <= 0:
            continue
        perimeter = float(cv2.arcLength(contour, True))
        x, y, w, h = cv2.boundingRect(contour)
        circularity = 4.0 * np.pi * area / max(perimeter * perimeter, 1e-8)
        aspect_ratio = float(w) / max(float(h), 1e-8)

        areas.append(area)
        circularities.append(float(np.clip(circularity, 0.0, 1.0)))
        aspect_ratios.append(aspect_ratio)

    total_pixels = float(mask.shape[0] * mask.shape[1])
    count = len(areas)
    return {
        "count": int(count),
        "density": float(count / max(total_pixels, 1.0)),
        "area_mean": float(np.mean(areas)) if areas else 0.0,
        "area_median": float(np.median(areas)) if areas else 0.0,
        "circularity_mean": float(np.mean(circularities)) if circularities else 0.0,
        "aspect_ratio_mean": float(np.mean(aspect_ratios)) if aspect_ratios else 0.0,
        "mask_ratio": float(np.mean(mask > 0)),
    }


def _nuclear_morphology_consistency(reference_img: np.ndarray, fused_img: np.ndarray) -> dict:
    ref_mask = _nuclei_like_mask(reference_img)
    fused_mask = _nuclei_like_mask(fused_img)
    ref_stats = _component_shape_stats(ref_mask)
    fused_stats = _component_shape_stats(fused_mask)

    keys = [
        "density",
        "area_mean",
        "area_median",
        "circularity_mean",
        "aspect_ratio_mean",
        "mask_ratio",
    ]
    diffs = {
        key: _relative_difference(ref_stats[key], fused_stats[key])
        for key in keys
    }
    mean_diff = float(np.mean(list(diffs.values()))) if diffs else 0.0
    return {
        "consistency_score": _clip01(1.0 - mean_diff),
        "normalized_difference": mean_diff,
        "reference_stats": ref_stats,
        "fused_stats": fused_stats,
        "component_differences": diffs,
    }


def _edge_consistency(reference_img: np.ndarray, fused_img: np.ndarray) -> dict:
    ref_gray = ensure_gray_uint8(reference_img)
    fused_gray = ensure_gray_uint8(fused_img)
    ref_edges = cv2.Canny(ref_gray, 64, 128)
    fused_edges = cv2.Canny(fused_gray, 64, 128)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ref_dil = cv2.dilate(ref_edges, kernel, iterations=1)
    fused_dil = cv2.dilate(fused_edges, kernel, iterations=1)

    tp = float(np.sum((fused_edges > 0) & (ref_dil > 0)))
    precision = tp / max(float(np.sum(fused_edges > 0)), 1.0)
    recall = float(np.sum((ref_edges > 0) & (fused_dil > 0))) / max(float(np.sum(ref_edges > 0)), 1.0)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-8)
    iou = tp / max(float(np.sum((fused_edges > 0) | (ref_edges > 0))), 1.0)

    return {
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "iou": float(iou),
        "reference_edge_ratio": float(np.mean(ref_edges > 0)),
        "fused_edge_ratio": float(np.mean(fused_edges > 0)),
    }


def _glcm_features(gray: np.ndarray, levels: int = 16) -> dict:
    gray_small = _resize_longest_side(gray, max_dim=512)
    q = np.floor(gray_small.astype(np.float32) * (levels / 256.0)).astype(np.int32)
    q = np.clip(q, 0, levels - 1)
    offsets = [(0, 1), (1, 0), (1, 1), (1, -1)]
    i_idx, j_idx = np.indices((levels, levels))
    contrast_vals: list[float] = []
    homogeneity_vals: list[float] = []
    energy_vals: list[float] = []
    correlation_vals: list[float] = []

    for dy, dx in offsets:
        y0 = max(0, -dy)
        y1 = q.shape[0] - max(0, dy)
        x0 = max(0, -dx)
        x1 = q.shape[1] - max(0, dx)
        if y1 <= y0 or x1 <= x0:
            continue

        a = q[y0:y1, x0:x1].reshape(-1)
        b = q[y0 + dy:y1 + dy, x0 + dx:x1 + dx].reshape(-1)
        glcm = np.zeros((levels, levels), dtype=np.float64)
        np.add.at(glcm, (a, b), 1.0)
        glcm += glcm.T
        total = float(glcm.sum())
        if total <= 0:
            continue
        glcm /= total

        contrast = float(np.sum(((i_idx - j_idx) ** 2) * glcm))
        homogeneity = float(np.sum(glcm / (1.0 + (i_idx - j_idx) ** 2)))
        energy = float(np.sum(glcm * glcm))

        px = glcm.sum(axis=1)
        py = glcm.sum(axis=0)
        mu_x = float(np.sum(np.arange(levels) * px))
        mu_y = float(np.sum(np.arange(levels) * py))
        sigma_x = float(np.sqrt(np.sum(((np.arange(levels) - mu_x) ** 2) * px)))
        sigma_y = float(np.sqrt(np.sum(((np.arange(levels) - mu_y) ** 2) * py)))
        if sigma_x <= 1e-8 or sigma_y <= 1e-8:
            correlation = 0.0
        else:
            correlation = float(
                np.sum((i_idx - mu_x) * (j_idx - mu_y) * glcm) / (sigma_x * sigma_y)
            )

        contrast_vals.append(contrast)
        homogeneity_vals.append(homogeneity)
        energy_vals.append(energy)
        correlation_vals.append(correlation)

    return {
        "contrast": float(np.mean(contrast_vals)) if contrast_vals else 0.0,
        "homogeneity": float(np.mean(homogeneity_vals)) if homogeneity_vals else 0.0,
        "energy": float(np.mean(energy_vals)) if energy_vals else 0.0,
        "correlation": float(np.mean(correlation_vals)) if correlation_vals else 0.0,
    }


def _texture_statistics_consistency(reference_img: np.ndarray, fused_img: np.ndarray) -> dict:
    ref_features = _glcm_features(ensure_gray_uint8(reference_img))
    fused_features = _glcm_features(ensure_gray_uint8(fused_img))
    diffs = {
        key: _relative_difference(ref_features[key], fused_features[key])
        for key in ref_features.keys()
    }
    mean_diff = float(np.mean(list(diffs.values()))) if diffs else 0.0
    return {
        "consistency_score": _clip01(1.0 - mean_diff),
        "normalized_difference": mean_diff,
        "reference_features": ref_features,
        "fused_features": fused_features,
        "feature_differences": diffs,
    }


def _hist_intersection(channel_a: np.ndarray, channel_b: np.ndarray, bins: int = 32) -> float:
    hist_a, _ = np.histogram(channel_a.reshape(-1), bins=bins, range=(0, 256))
    hist_b, _ = np.histogram(channel_b.reshape(-1), bins=bins, range=(0, 256))
    hist_a = hist_a.astype(np.float64)
    hist_b = hist_b.astype(np.float64)
    hist_a /= max(float(hist_a.sum()), 1.0)
    hist_b /= max(float(hist_b.sum()), 1.0)
    return float(np.sum(np.minimum(hist_a, hist_b)))


def _stain_consistency(reference_img: np.ndarray, fused_img: np.ndarray) -> dict:
    ref_lab = cv2.cvtColor(reference_img, cv2.COLOR_BGR2LAB)
    fused_lab = cv2.cvtColor(fused_img, cv2.COLOR_BGR2LAB)

    mean_diffs: list[float] = []
    std_diffs: list[float] = []
    intersections: list[float] = []
    channel_names = ["L", "a", "b"]
    channel_stats: dict[str, dict] = {}

    for idx, name in enumerate(channel_names):
        ref_ch = ref_lab[..., idx].astype(np.float32)
        fused_ch = fused_lab[..., idx].astype(np.float32)
        ref_mean = float(ref_ch.mean())
        fused_mean = float(fused_ch.mean())
        ref_std = float(ref_ch.std())
        fused_std = float(fused_ch.std())
        hist_intersection = _hist_intersection(ref_ch, fused_ch, bins=32)

        mean_diff = abs(ref_mean - fused_mean) / 255.0
        std_diff = abs(ref_std - fused_std) / 255.0
        mean_diffs.append(mean_diff)
        std_diffs.append(std_diff)
        intersections.append(hist_intersection)

        channel_stats[name] = {
            "reference_mean": ref_mean,
            "fused_mean": fused_mean,
            "reference_std": ref_std,
            "fused_std": fused_std,
            "histogram_intersection": hist_intersection,
        }

    mean_diff_avg = float(np.mean(mean_diffs)) if mean_diffs else 0.0
    std_diff_avg = float(np.mean(std_diffs)) if std_diffs else 0.0
    hist_intersection_avg = float(np.mean(intersections)) if intersections else 0.0
    consistency = _clip01(1.0 - 0.5 * (mean_diff_avg + std_diff_avg))
    consistency = float(0.5 * consistency + 0.5 * hist_intersection_avg)

    return {
        "consistency_score": consistency,
        "mean_difference": mean_diff_avg,
        "std_difference": std_diff_avg,
        "histogram_intersection": hist_intersection_avg,
        "channel_statistics": channel_stats,
    }


def compute_evaluation_metrics(
    source_images: list[np.ndarray],
    fused_img: np.ndarray,
    decision_map: np.ndarray,
    source_names: list[str] | None = None,
    mode: str = "simple",
) -> dict:
    if not source_images:
        raise ValueError("source_images must not be empty")

    fused_gray = ensure_gray_uint8(fused_img)
    source_grays = [ensure_gray_uint8(img) for img in source_images]
    if source_names is None:
        source_names = [f"source_{idx}" for idx in range(len(source_images))]

    entropy_source = [_shannon_entropy(gray) for gray in source_grays]
    sf_source = [_spatial_frequency(gray) for gray in source_grays]
    lap_source = [_laplacian_variance(gray) for gray in source_grays]
    ten_source = [_tenengrad_score(gray) for gray in source_grays]
    hfe_source = [_local_high_frequency_energy(gray) for gray in source_grays]

    normalized_mode = str(mode).strip().lower()
    if normalized_mode not in {"simple", "full"}:
        raise ValueError(f"Unsupported evaluation mode: {mode}")

    reference_img = build_selected_reference_image(source_images, decision_map)
    reference_metrics: dict
    pathology_metrics: dict
    if reference_img is None:
        reference_metrics = {
            "reference_mode": "decision_selected_hard_reference",
            "reference_available": False,
            "psnr": None,
            "ssim": None,
        }
        pathology_metrics = {
            "reference_mode": "decision_selected_hard_reference",
            "reference_available": False,
            "mode": normalized_mode,
        }
    else:
        reference_small = _resize_longest_side(reference_img, max_dim=1024)
        fused_small_color = _resize_longest_side(fused_img, max_dim=1024)
        reference_metrics = {
            "reference_mode": "decision_selected_hard_reference",
            "reference_available": True,
            "psnr": _psnr(reference_small, fused_small_color),
            "ssim": _ssim_color(reference_small, fused_small_color),
        }
        if normalized_mode == "full":
            pathology_metrics = {
                "reference_mode": "decision_selected_hard_reference",
                "reference_available": True,
                "mode": normalized_mode,
                "nuclear_morphology": _nuclear_morphology_consistency(reference_small, fused_small_color),
                "edge_consistency": _edge_consistency(reference_small, fused_small_color),
                "texture_statistics": _texture_statistics_consistency(reference_small, fused_small_color),
                "stain_consistency": _stain_consistency(reference_small, fused_small_color),
            }
        else:
            pathology_metrics = {
                "reference_mode": "decision_selected_hard_reference",
                "reference_available": True,
                "mode": normalized_mode,
                "nuclear_morphology": None,
                "edge_consistency": None,
                "texture_statistics": None,
                "stain_consistency": None,
            }

    if normalized_mode == "full":
        pairwise_max_dim = 1024
        glcm_levels = 16
        pairwise_fused = _resize_longest_side(fused_gray, max_dim=pairwise_max_dim)
        pairwise_sources = [_resize_longest_side(gray, max_dim=pairwise_max_dim) for gray in source_grays]
        mi_values = [_mutual_information(src_gray, pairwise_fused, bins=64) for src_gray in pairwise_sources]
        vif_values = [_vifp_pair(src_gray, pairwise_fused) for src_gray in pairwise_sources]
        qabf = _qabf_multi(pairwise_sources, pairwise_fused)
        local_hfe = _summary_vs_sources(_local_high_frequency_energy(fused_gray), hfe_source)
    else:
        pairwise_max_dim = 0
        glcm_levels = None
        mi_values = []
        vif_values = []
        qabf = 0.0
        local_hfe = None

    return {
        "evaluation_settings": {
            "mode": normalized_mode,
            "pairwise_max_dim": pairwise_max_dim,
            "glcm_levels": glcm_levels,
            "reference_mode": "decision_selected_hard_reference",
            "source_count": len(source_images),
            "source_names": source_names,
        },
        "fusion_information_preservation": {
            "qabf": float(qabf),
            "mutual_information_sum": float(np.sum(mi_values)) if mi_values else 0.0,
            "mutual_information_mean": float(np.mean(mi_values)) if mi_values else 0.0,
            "mutual_information_per_source": [float(v) for v in mi_values],
            "vif_mean": float(np.mean(vif_values)) if vif_values else 0.0,
            "vif_per_source": [float(v) for v in vif_values],
            "entropy": _summary_vs_sources(_shannon_entropy(fused_gray), entropy_source),
            "spatial_frequency": _summary_vs_sources(_spatial_frequency(fused_gray), sf_source),
        },
        "sharpness": {
            "laplacian_variance": _summary_vs_sources(_laplacian_variance(fused_gray), lap_source),
            "tenengrad": _summary_vs_sources(_tenengrad_score(fused_gray), ten_source),
            "local_high_frequency_energy": local_hfe,
        },
        "pathology_feature_fidelity": pathology_metrics,
        "reference_similarity": reference_metrics,
    }
