from __future__ import annotations

from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def project_root_from_file(current_file: str | Path) -> Path:
    """
    假设当前文件位于:
    G/MISR/src/utils/path_manager.py
    返回 G/
    """
    current_file = Path(current_file).resolve()
    return current_file.parents[3]


def get_dataset_root(project_root: str | Path) -> Path:
    return Path(project_root) / "Dataset"


def get_misr_root(project_root: str | Path) -> Path:
    return Path(project_root) / "MISR"


def get_reports_dir(project_root: str | Path) -> Path:
    return get_misr_root(project_root) / "outputs" / "reports"


def get_pseudo_gt_output_dir(
    project_root: str | Path,
    dataset_name: str,
    subset_name: str,
    region_id: str,
) -> Path:
    return (
        get_misr_root(project_root)
        / "outputs"
        / "pseudo_gt"
        / dataset_name
        / subset_name
        / region_id
    )


def get_registered_output_dir(
    project_root: str | Path,
    dataset_name: str,
    subset_name: str,
    region_id: str,
) -> Path:
    return (
        get_misr_root(project_root)
        / "outputs"
        / "registered"
        / dataset_name
        / subset_name
        / region_id
    )


def get_dataset_gt_dir(
    project_root: str | Path,
    dataset_name: str,
    subset_name: str,
    region_id: str,
) -> Path:
    return (
        get_dataset_root(project_root)
        / dataset_name
        / subset_name
        / region_id
        / "GT"
    )


def get_focus_map_output_dir(
    project_root: str | Path,
    dataset_name: str,
    subset_name: str,
    region_id: str,
) -> Path:
    return (
        Path(project_root)
        / "MISR"
        / "outputs"
        / "focus_maps"
        / dataset_name
        / subset_name
        / region_id
    )


def get_decision_map_output_dir(
    project_root: str | Path,
    dataset_name: str,
    subset_name: str,
    region_id: str,
) -> Path:
    return (
        Path(project_root)
        / "MISR"
        / "outputs"
        / "decision_maps"
        / dataset_name
        / subset_name
        / region_id
    )


def get_fused_output_dir(
    project_root: str | Path,
    method_name: str,
    dataset_name: str,
    subset_name: str,
    region_id: str,
) -> Path:
    return (
        Path(project_root)
        / "MISR"
        / "outputs"
        / "fused"
        / method_name
        / dataset_name
        / subset_name
        / region_id
    )


def get_cropped_output_dir(
    project_root: str | Path,
    dataset_name: str,
    subset_name: str,
    region_id: str,
) -> Path:
    return (
        Path(project_root)
        / "MISR"
        / "outputs"
        / "cropped"
        / dataset_name
        / subset_name
        / region_id
    )


def get_effective_stack_dir(
    project_root: str | Path,
    dataset_name: str,
    subset_name: str,
    region_id: str,
    fallback_ml_dir: str | Path | None = None,
) -> Path:
    cropped_dir = get_cropped_output_dir(
        project_root,
        dataset_name,
        subset_name,
        region_id,
    )
    if cropped_dir.exists() and any(
        p.is_file() and p.suffix.lower() in IMAGE_EXTS
        for p in cropped_dir.iterdir()
    ):
        return cropped_dir
    if fallback_ml_dir is not None:
        return Path(fallback_ml_dir)
    return cropped_dir
