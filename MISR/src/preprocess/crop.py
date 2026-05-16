from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def build_valid_mask(img: np.ndarray, threshold: int = 1) -> np.ndarray:
    gray = to_gray(img)
    return (gray > threshold).astype(np.uint8) * 255


def refine_mask(mask: np.ndarray, morph_kernel_size: int = 5) -> np.ndarray:
    refined = mask.astype(np.uint8)
    if morph_kernel_size and morph_kernel_size > 1:
        kernel = np.ones((morph_kernel_size, morph_kernel_size), np.uint8)
        refined = cv2.morphologyEx(refined, cv2.MORPH_OPEN, kernel)
        refined = cv2.morphologyEx(refined, cv2.MORPH_CLOSE, kernel)
    return refined


def intersect_valid_masks(images: List[np.ndarray], threshold: int = 1) -> np.ndarray:
    if len(images) == 0:
        raise ValueError("No images for valid mask intersection.")

    masks = [refine_mask(build_valid_mask(img, threshold=threshold), morph_kernel_size=5) for img in images]
    intersection = masks[0].copy()
    for mask in masks[1:]:
        intersection = cv2.bitwise_and(intersection, mask)
    return intersection


def mask_to_bbox(mask: np.ndarray, min_area: int = 100) -> Tuple[int, int, int, int]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        raise ValueError("No valid region found in mask.")

    x1 = int(xs.min())
    x2 = int(xs.max()) + 1
    y1 = int(ys.min())
    y2 = int(ys.max()) + 1

    if (x2 - x1) * (y2 - y1) < min_area:
        raise ValueError("Valid bbox area too small.")

    return x1, y1, x2, y2


def compute_common_valid_bbox(
    images: List[np.ndarray],
    threshold: int = 1,
) -> Tuple[int, int, int, int]:
    common_mask = intersect_valid_masks(images, threshold=threshold)
    return mask_to_bbox(common_mask)


def apply_bbox_crop(img: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    return img[y1:y2, x1:x2].copy()


def crop_stack_by_common_valid_region(
    images: List[np.ndarray],
    threshold: int = 1,
) -> tuple[List[np.ndarray], np.ndarray, Tuple[int, int, int, int]]:
    if len(images) == 0:
        raise ValueError("No images to crop.")

    common_mask = intersect_valid_masks(images, threshold=threshold)
    bbox = mask_to_bbox(common_mask)
    cropped = [apply_bbox_crop(img, bbox) for img in images]
    cropped_mask = apply_bbox_crop(common_mask, bbox)
    return cropped, cropped_mask, bbox
