from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
MISR_ROOT = CURRENT_DIR.parent
PROJECT_ROOT = MISR_ROOT.parent
sys.path.append(str(MISR_ROOT / "src"))

from preprocess.crop import apply_bbox_crop, compute_common_valid_bbox
from preprocess.register_adaptive import list_images
from utils.path_manager import get_cropped_output_dir, get_registered_output_dir, get_reports_dir
from utils.pipeline_common import (
    clear_image_files,
    filter_rows,
    load_sample_ids_file,
    load_manifest_rows,
    now_str,
    prune_empty_parents,
    read_color_image,
    save_image,
    save_manifest_rows,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Crop registered stacks to the common valid region and save them to outputs/cropped."
    )
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--subset_name", type=str, default=None)
    parser.add_argument("--region_id", type=str, default=None)
    parser.add_argument("--sample_id", type=str, default=None)
    parser.add_argument("--sample_ids_file", type=str, default=None, help="Text file with one sample_id per line.")
    parser.add_argument("--threshold", type=int, default=1)
    parser.add_argument("--min_images", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--skip_done",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip samples whose cropped stack already exists.",
    )
    parser.add_argument("--flush_every", type=int, default=20)
    return parser.parse_args()


def update_status(
    row: dict,
    crop_status: str | None = None,
    sample_status: str | None = None,
    error_msg: str = "",
) -> None:
    if crop_status is not None:
        row["crop_status"] = crop_status
    if sample_status is not None:
        row["sample_status"] = sample_status
    row["last_error"] = error_msg
    row["last_update_time"] = now_str()


def save_images(images: list, names: list[str], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for img, name in zip(images, names):
        save_image(out_dir / name, img)


def load_crop_hint_bbox(reg_dir: Path, image_names: list[str], threshold: int) -> tuple[int, int, int, int] | None:
    hint_path = reg_dir / "crop_hint.json"
    if not hint_path.exists():
        return None
    try:
        hint = json.loads(hint_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    if int(hint.get("threshold", -1)) != int(threshold):
        return None
    if list(hint.get("image_names", [])) != list(image_names):
        return None

    bbox = hint.get("bbox_xyxy")
    if not isinstance(bbox, list) or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = [int(v) for v in bbox]
    except Exception:
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def stream_crop_registered_images(
    image_paths: list[Path],
    bbox: tuple[int, int, int, int],
    out_dir: Path,
) -> tuple[int, int]:
    cropped_shape: tuple[int, int] | None = None
    for path in image_paths:
        cropped = apply_bbox_crop(read_color_image(path), bbox)
        save_image(out_dir / path.name, cropped)
        if cropped_shape is None:
            cropped_shape = tuple(int(v) for v in cropped.shape[:2])
    if cropped_shape is None:
        raise ValueError("No registered images to crop.")
    return cropped_shape


def cropped_output_complete(cropped_dir: Path, min_images: int) -> bool:
    if not cropped_dir.exists():
        return False
    meta_path = cropped_dir / "crop_meta.json"
    if not meta_path.exists():
        return False
    image_files = [
        p
        for p in cropped_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
    ]
    if len(image_files) < min_images:
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    expected_num = int(meta.get("num_images", 0) or 0)
    if expected_num > 0 and len(image_files) != expected_num:
        return False
    return True


def legacy_ml_overwrite_complete(ml_dir: Path, min_images: int) -> bool:
    if not ml_dir.exists():
        return False
    meta_path = ml_dir / "ml_update_meta.json"
    if not meta_path.exists():
        return False
    image_files = [
        p
        for p in ml_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
    ]
    if len(image_files) < min_images:
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    expected_num = int(meta.get("num_images", 0) or 0)
    if expected_num > 0 and len(image_files) != expected_num:
        return False
    return True


def main() -> None:
    args = parse_args()
    manifest_csv = get_reports_dir(PROJECT_ROOT) / "dataset_manifest.csv"
    rows = load_manifest_rows(manifest_csv)
    sample_ids = load_sample_ids_file(args.sample_ids_file)
    target_rows = filter_rows(
        rows,
        dataset_name=args.dataset_name,
        subset_name=args.subset_name,
        region_id=args.region_id,
        sample_id=args.sample_id,
        sample_ids=sample_ids,
    )

    if not target_rows:
        print("[INFO] No matched samples.")
        return

    total = 0
    ok_count = 0
    skip_count = 0
    error_count = 0
    processed_since_flush = 0

    for row in target_rows:
        total += 1
        sample_id = row["sample_id"]

        if row.get("register_status") not in {"done", "partial"}:
            msg = f"register_status={row.get('register_status', '')}, skip crop"
            update_status(row, crop_status="skipped", error_msg=msg)
            print(f"[SKIP] {sample_id}: {msg}")
            skip_count += 1
            continue

        ml_dir = Path(row["ml_dir"])
        cropped_dir = get_cropped_output_dir(
            PROJECT_ROOT,
            row["dataset_name"],
            row["subset_name"],
            row["region_id"],
        )
        reg_dir = get_registered_output_dir(
            PROJECT_ROOT,
            row["dataset_name"],
            row["subset_name"],
            row["region_id"],
        )

        image_paths = list_images(reg_dir) if reg_dir.exists() else []
        if args.skip_done and not args.overwrite and row.get("crop_status") == "done":
            if cropped_output_complete(cropped_dir, min_images=args.min_images):
                print(f"[SKIP] {sample_id}: crop already done")
                skip_count += 1
                continue
            if legacy_ml_overwrite_complete(ml_dir, min_images=args.min_images):
                print(f"[SKIP] {sample_id}: crop already done (legacy ML output)")
                skip_count += 1
                continue

        if not reg_dir.exists():
            msg = "registered dir not found"
            update_status(row, crop_status="error", sample_status="error", error_msg=msg)
            print(f"[ERROR] {sample_id}: {msg}")
            error_count += 1
            processed_since_flush += 1
            if processed_since_flush >= args.flush_every:
                save_manifest_rows(manifest_csv, rows)
                processed_since_flush = 0
            continue

        if len(image_paths) < args.min_images:
            msg = f"less than {args.min_images} registered images"
            update_status(row, crop_status="skipped", error_msg=msg)
            print(f"[SKIP] {sample_id}: {msg}")
            skip_count += 1
            processed_since_flush += 1
            if processed_since_flush >= args.flush_every:
                save_manifest_rows(manifest_csv, rows)
                processed_since_flush = 0
            continue

        try:
            names = [p.name for p in image_paths]
            bbox = load_crop_hint_bbox(reg_dir, names, threshold=args.threshold)
            crop_source = "register_hint"
            cropped_dir.mkdir(parents=True, exist_ok=True)
            clear_image_files(cropped_dir)

            if bbox is not None:
                cropped_shape = stream_crop_registered_images(image_paths, bbox, cropped_dir)
            else:
                crop_source = "recomputed_intersection"
                images = [read_color_image(p) for p in image_paths]
                bbox = compute_common_valid_bbox(images, threshold=args.threshold)
                cropped_images = [apply_bbox_crop(img, bbox) for img in images]
                save_images(cropped_images, names, cropped_dir)
                cropped_shape = tuple(int(v) for v in cropped_images[0].shape[:2])

            write_json(
                cropped_dir / "crop_meta.json",
                {
                    "sample_id": row["sample_id"],
                    "dataset_name": row["dataset_name"],
                    "subset_name": row["subset_name"],
                    "region_id": row["region_id"],
                    "num_images": len(image_paths),
                    "bbox_xyxy": [int(x) for x in bbox],
                    "cropped_shape_hw": list(cropped_shape),
                    "writes_back_to_ml": False,
                    "output_semantics": "cropped_registered_stack",
                    "output_dir": str(cropped_dir),
                    "original_ml_dir": str(ml_dir),
                    "source_dir": str(reg_dir),
                    "crop_source": crop_source,
                },
            )

            shutil.rmtree(reg_dir)
            prune_empty_parents(reg_dir.parent, MISR_ROOT / "outputs" / "registered")

            update_status(
                row,
                crop_status="done",
                sample_status="cropped",
                error_msg="",
            )
            print(
                f"[OK] {sample_id}: bbox={bbox}, cropped_shape={cropped_shape}, "
                f"source={crop_source}, out_dir={cropped_dir}"
            )
            ok_count += 1
        except Exception as e:
            update_status(row, crop_status="error", sample_status="error", error_msg=str(e))
            print(f"[ERROR] {sample_id}: {e}")
            error_count += 1

        processed_since_flush += 1
        if processed_since_flush >= args.flush_every:
            save_manifest_rows(manifest_csv, rows)
            processed_since_flush = 0

    save_manifest_rows(manifest_csv, rows)
    print("\n[SUMMARY]")
    print(f"Matched : {len(target_rows)}")
    print(f"Visited : {total}")
    print(f"OK      : {ok_count}")
    print(f"Skip    : {skip_count}")
    print(f"Error   : {error_count}")


if __name__ == "__main__":
    main()
