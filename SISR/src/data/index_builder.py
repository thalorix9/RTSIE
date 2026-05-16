from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .parser import SingleImageSample, iter_region_dirs, parse_region_dir
from utils.io import write_csv, write_json


def build_index(dataset_root: str | Path) -> list[SingleImageSample]:
    records: list[SingleImageSample] = []
    for region_dir in iter_region_dirs(dataset_root):
        records.extend(parse_region_dir(region_dir))
    return records


def records_to_rows(records: Iterable[SingleImageSample]) -> list[dict]:
    return [record.to_dict() for record in records]


def save_index(records: Iterable[SingleImageSample], output_path: str | Path) -> Path:
    output_path = Path(output_path)
    rows = records_to_rows(records)
    if output_path.suffix.lower() == ".csv":
        return write_csv(rows, output_path)
    return write_json(rows, output_path)
