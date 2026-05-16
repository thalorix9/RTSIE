from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json
from typing import Iterable


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


@dataclass
class SingleImageSample:
    dataset_name: str
    subset_name: str
    region_id: str
    sample_id: str
    image_name: str
    image_path: str
    gt_path: str
    meta_path: str
    level: int
    clarity_score: float

    def to_dict(self) -> dict:
        return asdict(self)


def build_sample_id(dataset_name: str, subset_name: str, region_id: str) -> str:
    return f"{dataset_name}__{subset_name}__{region_id}"


def parse_image_name(image_name: str) -> tuple[str, int, float]:
    stem = Path(image_name).stem
    parts = stem.rsplit("_", 2)
    if len(parts) != 3:
        raise ValueError(f"Invalid ML image name: {image_name}")
    region_part, level_text, clarity_text = parts
    return region_part, int(level_text), float(clarity_text)


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTS


def iter_region_dirs(dataset_root: str | Path) -> Iterable[Path]:
    dataset_root = Path(dataset_root)
    for dataset_dir in sorted(dataset_root.iterdir()):
        if not dataset_dir.is_dir():
            continue
        for subset_dir in sorted(dataset_dir.iterdir()):
            if not subset_dir.is_dir():
                continue
            for region_dir in sorted(subset_dir.iterdir()):
                if (region_dir / "ML").is_dir():
                    yield region_dir


def parse_region_dir(region_dir: str | Path) -> list[SingleImageSample]:
    region_dir = Path(region_dir)
    dataset_name = region_dir.parent.parent.name
    subset_name = region_dir.parent.name
    region_id = region_dir.name
    sample_id = build_sample_id(dataset_name, subset_name, region_id)
    ml_dir = region_dir / "ML"
    gt_path = region_dir / "GT" / "pseudo_gt.png"
    meta_path = region_dir / "GT" / "meta.json"

    samples: list[SingleImageSample] = []
    for image_path in sorted(path for path in ml_dir.iterdir() if is_image_file(path)):
        parsed_region, level, clarity_score = parse_image_name(image_path.name)
        if parsed_region != region_id:
            raise ValueError(
                f"Region mismatch for {image_path.name}: expected {region_id}, got {parsed_region}"
            )
        samples.append(
            SingleImageSample(
                dataset_name=dataset_name,
                subset_name=subset_name,
                region_id=region_id,
                sample_id=sample_id,
                image_name=image_path.name,
                image_path=str(image_path.resolve()),
                gt_path=str(gt_path.resolve()),
                meta_path=str(meta_path.resolve()),
                level=level,
                clarity_score=clarity_score,
            )
        )
    return samples


def load_meta(meta_path: str | Path) -> dict:
    with open(meta_path, "r", encoding="utf-8") as handle:
        return json.load(handle)

