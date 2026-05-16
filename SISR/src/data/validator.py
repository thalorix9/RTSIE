from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

from .parser import is_image_file, load_meta


@dataclass
class ValidationIssue:
    level: str
    message: str


@dataclass
class ValidationResult:
    region_dir: str
    sample_id: str
    valid: bool
    issues: list[ValidationIssue] = field(default_factory=list)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["issues"] = [asdict(issue) for issue in self.issues]
        return data


def validate_region_dir(region_dir: str | Path) -> ValidationResult:
    region_dir = Path(region_dir)
    dataset_name = region_dir.parent.parent.name
    subset_name = region_dir.parent.name
    region_id = region_dir.name
    sample_id = f"{dataset_name}__{subset_name}__{region_id}"
    ml_dir = region_dir / "ML"
    gt_dir = region_dir / "GT"
    gt_path = gt_dir / "pseudo_gt.png"
    meta_path = gt_dir / "meta.json"

    issues: list[ValidationIssue] = []

    if not ml_dir.is_dir():
        issues.append(ValidationIssue("error", "Missing ML directory"))
    image_paths = sorted(path for path in ml_dir.iterdir() if is_image_file(path)) if ml_dir.exists() else []
    if not image_paths:
        issues.append(ValidationIssue("error", "No ML images found"))

    if not gt_path.is_file():
        issues.append(ValidationIssue("error", "Missing GT/pseudo_gt.png"))
    if not meta_path.is_file():
        issues.append(ValidationIssue("error", "Missing GT/meta.json"))

    if meta_path.is_file():
        meta = load_meta(meta_path)
        meta_num_images = int(meta.get("num_images", -1))
        if meta_num_images != len(image_paths):
            issues.append(
                ValidationIssue(
                    "error",
                    f"meta.json num_images={meta_num_images} does not match ML count={len(image_paths)}",
                )
            )
        fusion_stats = meta.get("fusion_weight_stats") or {}
        fusion_num_images = fusion_stats.get("num_images")
        if fusion_num_images is not None and int(fusion_num_images) != len(image_paths):
            issues.append(
                ValidationIssue(
                    "error",
                    f"fusion_weight_stats.num_images={fusion_num_images} does not match ML count={len(image_paths)}",
                )
            )
        fusion_names = fusion_stats.get("image_names") or []
        actual_names = [path.name for path in image_paths]
        if fusion_names and sorted(fusion_names) != sorted(actual_names):
            issues.append(ValidationIssue("error", "fusion_weight_stats.image_names mismatch"))

    return ValidationResult(
        region_dir=str(region_dir.resolve()),
        sample_id=sample_id,
        valid=not any(issue.level == "error" for issue in issues),
        issues=issues,
    )

