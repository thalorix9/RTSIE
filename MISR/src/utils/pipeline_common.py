from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


BASE_MANIFEST_COLUMNS = [
    "dataset_name",
    "subset_name",
    "region_id",
    "sample_id",
    "ml_dir",
    "gt_dir",
    "num_slices",
    "has_gt_dir",
    "has_gt_image",
]

STATUS_COLUMNS = [
    "scan_time",
    "sample_status",
    "register_status",
    "crop_status",
    "focus_status",
    "decision_status",
    "fusion_status",
    "export_status",
    "last_error",
    "last_update_time",
]

MANIFEST_COLUMNS = BASE_MANIFEST_COLUMNS + STATUS_COLUMNS

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
RESERVED_IMAGE_NAMES = {
    "common_valid_mask.png",
    "decision_map_vis.png",
    "confidence_map_vis.png",
    "pseudo_gt.png",
    "ignore_mask.png",
    "disagreement_vis.png",
    "fused.png",
    "fused.jpg",
    "artifact_mask.png",
    "artifact_overlap_mask.png",
}


def now_str() -> str:
    return datetime.now().isoformat(timespec="seconds")


def ensure_status_columns(row: dict) -> dict:
    row = {col: row.get(col, "") for col in MANIFEST_COLUMNS}
    for col in STATUS_COLUMNS:
        row.setdefault(col, "")
    return row


def load_manifest_rows(csv_path: str | Path) -> list[dict]:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Manifest not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return [ensure_status_columns(dict(row)) for row in reader]


def save_manifest_rows(csv_path: str | Path, rows: list[dict]) -> None:
    csv_path = Path(csv_path)
    if not rows:
        return

    sanitized_rows = [ensure_status_columns(dict(row)) for row in rows]
    fieldnames = list(MANIFEST_COLUMNS)
    for col in STATUS_COLUMNS:
        if col not in fieldnames:
            fieldnames.append(col)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in sanitized_rows:
            writer.writerow(row)


def filter_rows(
    rows: Iterable[dict],
    dataset_name: str | None = None,
    subset_name: str | None = None,
    region_id: str | None = None,
    sample_id: str | None = None,
    sample_ids: set[str] | None = None,
    with_index: bool = False,
) -> list:
    out = []
    iterator = enumerate(rows) if with_index else rows
    for item in iterator:
        if with_index:
            idx, row = item
        else:
            row = item
        if dataset_name and row.get("dataset_name") != dataset_name:
            continue
        if subset_name and row.get("subset_name") != subset_name:
            continue
        if region_id and row.get("region_id") != region_id:
            continue
        if sample_id and row.get("sample_id") != sample_id:
            continue
        if sample_ids is not None and row.get("sample_id") not in sample_ids:
            continue
        out.append((idx, row) if with_index else row)
    return out


def load_sample_ids_file(path: str | Path | None) -> set[str] | None:
    if path is None:
        return None
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"sample_ids_file not found: {path}")

    sample_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            sample_id = line.strip()
            if not sample_id or sample_id.startswith("#"):
                continue
            sample_ids.add(sample_id)
    return sample_ids


def list_stack_images(
    folder: str | Path,
    reserved_names: set[str] | None = None,
) -> list[Path]:
    folder = Path(folder)
    if not folder.exists():
        return []

    reserved_names = RESERVED_IMAGE_NAMES if reserved_names is None else reserved_names
    paths: list[Path] = []
    for p in folder.iterdir():
        if not p.is_file():
            continue
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        if p.name in reserved_names:
            continue
        paths.append(p)
    return sorted(paths)


def clear_image_files(folder: str | Path) -> None:
    folder = Path(folder)
    if not folder.exists():
        return
    for p in folder.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            p.unlink()


def read_color_image(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")
    return img


def read_gray_image(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")
    return img


def save_image(path: str | Path, img: np.ndarray, jpeg_quality: int | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    params: list[int] = []
    if path.suffix.lower() in {".jpg", ".jpeg"} and jpeg_quality is not None:
        params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)]
    ok = cv2.imwrite(str(path), img, params)
    if not ok:
        raise ValueError(f"Failed to save image: {path}")


def write_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def prune_empty_parents(path: str | Path, stop_at: str | Path) -> None:
    current = Path(path)
    stop_at = Path(stop_at)
    while current.exists() and current != stop_at:
        try:
            next(current.iterdir())
            break
        except StopIteration:
            current.rmdir()
            current = current.parent
        except OSError:
            break


def resolve_process_workers(sample_workers: int, num_jobs: int, cap: int = 8) -> int:
    if num_jobs <= 1:
        return 1
    if sample_workers <= 0:
        cpu_count = max(1, os_cpu_count())
        return max(1, min(cap, cpu_count, num_jobs))
    return max(1, min(sample_workers, num_jobs))


def os_cpu_count() -> int:
    try:
        import os

        return os.cpu_count() or 1
    except Exception:
        return 1
