from __future__ import annotations

from dataclasses import dataclass, asdict, fields
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional
import csv
import json


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
DEFAULT_STATUS = "pending"
DATETIME_FMT_EXAMPLE = "2026-04-03T14:00:00"


@dataclass
class SampleRecord:
    dataset_name: str
    subset_name: str
    region_id: str
    sample_id: str
    ml_dir: str
    gt_dir: str
    num_slices: int
    has_gt_dir: bool
    has_gt_image: bool
    scan_time: str = ""
    sample_status: str = "scanned"
    register_status: str = DEFAULT_STATUS
    crop_status: str = DEFAULT_STATUS
    focus_status: str = DEFAULT_STATUS
    decision_status: str = DEFAULT_STATUS
    fusion_status: str = DEFAULT_STATUS
    export_status: str = DEFAULT_STATUS
    last_error: str = ""
    last_update_time: str = ""


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTS


def find_gt_image(gt_dir: Path) -> bool:
    if not gt_dir.exists():
        return False
    candidates = ["pseudo_gt.png", "pseudo_gt.jpg", "pseudo_gt.tif", "pseudo_gt.tiff"]
    for name in candidates:
        if (gt_dir / name).exists():
            return True
    return False


def build_sample_id(dataset_name: str, subset_name: str, region_id: str) -> str:
    return f"{dataset_name}__{subset_name}__{region_id}"


def _iter_filtered_dirs(root: Path, target_name: Optional[str]) -> Iterable[Path]:
    for path in sorted(root.iterdir()):
        if not path.is_dir():
            continue
        if target_name is not None and path.name != target_name:
            continue
        yield path


def _record_status_from_slice_count(num_slices: int) -> str:
    return "scanned" if num_slices > 0 else "empty"


def scan_dataset_root(
    dataset_root: str | Path,
    dataset_name: Optional[str] = None,
    subset_name: Optional[str] = None,
    region_id: Optional[str] = None,
) -> List[SampleRecord]:
    """
    扫描结构:
    Dataset/{dataset_name}/{subset_name}/{region_id}/ML
    Dataset/{dataset_name}/{subset_name}/{region_id}/GT

    支持按 dataset/subset/region 过滤扫描，便于大数据量下的增量处理。
    """
    dataset_root = Path(dataset_root)
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    records: List[SampleRecord] = []
    scan_time = now_iso()

    for dataset_dir in _iter_filtered_dirs(dataset_root, dataset_name):
        current_dataset_name = dataset_dir.name

        for subset_dir in _iter_filtered_dirs(dataset_dir, subset_name):
            current_subset_name = subset_dir.name

            for region_dir in _iter_filtered_dirs(subset_dir, region_id):
                current_region_id = region_dir.name
                ml_dir = region_dir / "ML"
                gt_dir = region_dir / "GT"

                if not ml_dir.exists() or not ml_dir.is_dir():
                    continue

                slice_files = sorted([p for p in ml_dir.iterdir() if is_image_file(p)])
                num_slices = len(slice_files)

                record = SampleRecord(
                    dataset_name=current_dataset_name,
                    subset_name=current_subset_name,
                    region_id=current_region_id,
                    sample_id=build_sample_id(
                        current_dataset_name,
                        current_subset_name,
                        current_region_id,
                    ),
                    ml_dir=str(ml_dir.resolve()),
                    gt_dir=str(gt_dir.resolve()),
                    num_slices=num_slices,
                    has_gt_dir=gt_dir.exists(),
                    has_gt_image=find_gt_image(gt_dir),
                    scan_time=scan_time,
                    sample_status=_record_status_from_slice_count(num_slices),
                    last_update_time=scan_time,
                )
                records.append(record)

    return records


def record_headers() -> List[str]:
    return [f.name for f in fields(SampleRecord)]


def _parse_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"true", "1", "yes", "y"}


def _parse_int(value: object, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _coerce_row_to_record(row: Dict[str, object]) -> SampleRecord:
    headers = set(record_headers())
    normalized = {key: row.get(key, "") for key in headers}
    return SampleRecord(
        dataset_name=str(normalized["dataset_name"]),
        subset_name=str(normalized["subset_name"]),
        region_id=str(normalized["region_id"]),
        sample_id=str(normalized["sample_id"]),
        ml_dir=str(normalized["ml_dir"]),
        gt_dir=str(normalized["gt_dir"]),
        num_slices=_parse_int(normalized["num_slices"]),
        has_gt_dir=_parse_bool(normalized["has_gt_dir"]),
        has_gt_image=_parse_bool(normalized["has_gt_image"]),
        scan_time=str(normalized["scan_time"] or ""),
        sample_status=str(normalized["sample_status"] or "scanned"),
        register_status=str(normalized["register_status"] or DEFAULT_STATUS),
        crop_status=str(normalized["crop_status"] or DEFAULT_STATUS),
        focus_status=str(normalized["focus_status"] or DEFAULT_STATUS),
        decision_status=str(normalized["decision_status"] or DEFAULT_STATUS),
        fusion_status=str(normalized["fusion_status"] or DEFAULT_STATUS),
        export_status=str(normalized["export_status"] or DEFAULT_STATUS),
        last_error=str(normalized["last_error"] or ""),
        last_update_time=str(normalized["last_update_time"] or ""),
    )


def save_manifest_csv(records: List[SampleRecord], output_csv: str | Path) -> None:
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    headers = record_headers()
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))


def save_manifest_json(records: List[SampleRecord], output_json: str | Path) -> None:
    output_json = Path(output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    data = [asdict(r) for r in records]
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_manifest_csv(manifest_csv: str | Path) -> List[SampleRecord]:
    manifest_csv = Path(manifest_csv)
    if not manifest_csv.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_csv}")

    records: List[SampleRecord] = []
    with open(manifest_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(_coerce_row_to_record(dict(row)))
    return records


def load_manifest_json(manifest_json: str | Path) -> List[SampleRecord]:
    manifest_json = Path(manifest_json)
    if not manifest_json.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_json}")

    with open(manifest_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    return [_coerce_row_to_record(row) for row in data]


def records_to_map(records: Iterable[SampleRecord]) -> Dict[str, SampleRecord]:
    return {record.sample_id: record for record in records}


def merge_records_with_existing(
    new_records: List[SampleRecord],
    existing_records: List[SampleRecord],
) -> List[SampleRecord]:
    """
    用新扫描结果更新旧 manifest，同时保留后续流程写入的状态字段。
    适用于大数据量场景下的增量扫描和局部重扫。
    """
    existing_map = records_to_map(existing_records)
    merged_map = dict(existing_map)

    for new_record in new_records:
        old_record = existing_map.get(new_record.sample_id)
        if old_record is None:
            merged_map[new_record.sample_id] = new_record
            continue

        merged_map[new_record.sample_id] = SampleRecord(
            dataset_name=new_record.dataset_name,
            subset_name=new_record.subset_name,
            region_id=new_record.region_id,
            sample_id=new_record.sample_id,
            ml_dir=new_record.ml_dir,
            gt_dir=new_record.gt_dir,
            num_slices=new_record.num_slices,
            has_gt_dir=new_record.has_gt_dir,
            has_gt_image=new_record.has_gt_image,
            scan_time=new_record.scan_time or old_record.scan_time,
            sample_status=new_record.sample_status or old_record.sample_status,
            register_status=old_record.register_status,
            crop_status=old_record.crop_status,
            focus_status=old_record.focus_status,
            decision_status=old_record.decision_status,
            fusion_status=old_record.fusion_status,
            export_status=old_record.export_status,
            last_error=old_record.last_error,
            last_update_time=new_record.last_update_time or old_record.last_update_time,
        )

    return sorted(
        merged_map.values(),
        key=lambda r: (r.dataset_name, r.subset_name, r.region_id),
    )


def filter_records(
    records: Iterable[SampleRecord],
    dataset_name: Optional[str] = None,
    subset_name: Optional[str] = None,
    region_id: Optional[str] = None,
) -> List[SampleRecord]:
    filtered: List[SampleRecord] = []
    for record in records:
        if dataset_name is not None and record.dataset_name != dataset_name:
            continue
        if subset_name is not None and record.subset_name != subset_name:
            continue
        if region_id is not None and record.region_id != region_id:
            continue
        filtered.append(record)
    return filtered


def summarize_records(records: Iterable[SampleRecord]) -> Dict[str, object]:
    records = list(records)
    dataset_counts: Dict[str, int] = {}
    subset_counts: Dict[str, int] = {}
    missing_gt_dir = 0
    missing_gt_image = 0
    empty_ml = 0
    total_slices = 0

    for record in records:
        dataset_counts[record.dataset_name] = dataset_counts.get(record.dataset_name, 0) + 1
        subset_key = f"{record.dataset_name}/{record.subset_name}"
        subset_counts[subset_key] = subset_counts.get(subset_key, 0) + 1
        if not record.has_gt_dir:
            missing_gt_dir += 1
        if not record.has_gt_image:
            missing_gt_image += 1
        if record.num_slices <= 0:
            empty_ml += 1
        total_slices += record.num_slices

    return {
        "total_samples": len(records),
        "total_slices": total_slices,
        "avg_slices_per_sample": (total_slices / len(records)) if records else 0.0,
        "missing_gt_dir": missing_gt_dir,
        "missing_gt_image": missing_gt_image,
        "empty_ml": empty_ml,
        "dataset_counts": dataset_counts,
        "subset_counts": subset_counts,
    }
