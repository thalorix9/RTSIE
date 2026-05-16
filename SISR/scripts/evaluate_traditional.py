from __future__ import annotations

import argparse
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageFilter, ImageOps
import torch

try:
    import cv2
except ImportError:  # pragma: no cover - optional traditional baselines
    cv2 = None

from _bootstrap import bootstrap

PROJECT_ROOT = bootstrap()

from data.dataset import align_image_pair, filter_records, load_records, read_image  # noqa: E402
from infer.preprocess import tensor_to_image  # noqa: E402
from metrics.pathology_fidelity import compute_pathology_feature_fidelity  # noqa: E402
from metrics.psnr import compute_psnr  # noqa: E402
from metrics.ssim import compute_ssim  # noqa: E402
from utils.config import load_config  # noqa: E402
from utils.io import write_json  # noqa: E402
from utils.runtime import load_valid_sample_ids, resolve_image_mode, resolve_normalize_mode  # noqa: E402


def _safe_stem(sample_id: str, image_name: str) -> str:
    stem = f"{sample_id}__{Path(image_name).stem}"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", stem)


def _array_to_tensor(array: np.ndarray, normalize_mode: str) -> torch.Tensor:
    array = array.astype("float32")
    if normalize_mode == "minus_one_one":
        array = (array / 127.5) - 1.0
    else:
        array = array / 255.0
    if array.ndim == 2:
        array = array[None, ...]
    else:
        array = array.transpose(2, 0, 1)
    return torch.from_numpy(array.copy()).unsqueeze(0)


def _array_to_image(array: np.ndarray, image_mode: str) -> Image.Image:
    array = np.asarray(array)
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).round().astype("uint8")
    return Image.fromarray(array, mode=image_mode)


def _require_cv2(method: str):
    if cv2 is None:
        raise RuntimeError(f"{method} requires opencv-python, but cv2 is not available.")
    return cv2


def _cv2_to_pil_rgb(array: np.ndarray, image_mode: str) -> Image.Image:
    if image_mode == "RGB":
        return Image.fromarray(array, mode="RGB")
    if image_mode == "L":
        return Image.fromarray(array, mode="L")
    return Image.fromarray(array).convert(image_mode)


def _apply_clahe(image: Image.Image, image_mode: str) -> Image.Image:
    cv = _require_cv2("clahe")
    array = np.asarray(image)
    if image_mode == "RGB":
        lab = cv.cvtColor(array, cv.COLOR_RGB2LAB)
        l_channel, a_channel, b_channel = cv.split(lab)
        clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced_l = clahe.apply(l_channel)
        enhanced = cv.merge((enhanced_l, a_channel, b_channel))
        return _cv2_to_pil_rgb(cv.cvtColor(enhanced, cv.COLOR_LAB2RGB), image_mode)
    clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return _cv2_to_pil_rgb(clahe.apply(array), image_mode)


def _apply_nlm(image: Image.Image, image_mode: str) -> Image.Image:
    cv = _require_cv2("nlm")
    array = np.asarray(image)
    if image_mode == "RGB":
        denoised = cv.fastNlMeansDenoisingColored(array, None, 7, 7, 7, 21)
        return _cv2_to_pil_rgb(denoised, image_mode)
    denoised = cv.fastNlMeansDenoising(array, None, 7, 7, 21)
    return _cv2_to_pil_rgb(denoised, image_mode)


def _restore_with_method(image: Image.Image, method: str) -> Image.Image:
    if method == "identity":
        return image.copy()
    if method == "unsharp":
        return image.filter(ImageFilter.UnsharpMask(radius=2.0, percent=150, threshold=3))
    if method == "autocontrast":
        return ImageOps.autocontrast(image, cutoff=1)
    if method == "autocontrast_unsharp":
        enhanced = ImageOps.autocontrast(image, cutoff=1)
        return enhanced.filter(ImageFilter.UnsharpMask(radius=2.0, percent=150, threshold=3))
    if method == "clahe":
        return _apply_clahe(image, image.mode)
    if method == "nlm":
        return _apply_nlm(image, image.mode)
    if method == "clahe_nlm":
        return _apply_nlm(_apply_clahe(image, image.mode), image.mode)
    if method == "bicubic_downup":
        width, height = image.size
        down = image.resize((max(width // 2, 1), max(height // 2, 1)), Image.Resampling.BICUBIC)
        return down.resize((width, height), Image.Resampling.BICUBIC)
    if method == "lanczos_downup":
        width, height = image.size
        down = image.resize((max(width // 2, 1), max(height // 2, 1)), Image.Resampling.LANCZOS)
        return down.resize((width, height), Image.Resampling.LANCZOS)
    raise ValueError(f"Unsupported traditional method: {method}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default=str(PROJECT_ROOT.parent / "artifacts" / "indices" / "index.json"))
    parser.add_argument("--split", default=str(PROJECT_ROOT.parent / "artifacts" / "indices" / "split_valid_ml1.json"))
    parser.add_argument(
        "--validation-report",
        default=str(PROJECT_ROOT.parent / "artifacts" / "reports" / "validation.json"),
    )
    parser.add_argument("--dataset-name", default="MultiLayerImages-1")
    parser.add_argument("--dataset-config", default=str(PROJECT_ROOT / "configs" / "data" / "dataset.yaml"))
    parser.add_argument("--model-config", default=str(PROJECT_ROOT / "configs" / "model" / "rtsie_quality_15ms.yaml"))
    parser.add_argument("--split-name", default="test", choices=["train", "val", "test"])
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument(
        "--method",
        required=True,
        choices=[
            "identity",
            "unsharp",
            "autocontrast",
            "autocontrast_unsharp",
            "clahe",
            "nlm",
            "clahe_nlm",
            "bicubic_downup",
            "lanczos_downup",
        ],
    )
    parser.add_argument("--report-out", required=True)
    parser.add_argument("--save-images-dir", default=None)
    parser.add_argument("--save-image-limit", type=int, default=0, help="0 saves all evaluated samples")
    parser.add_argument(
        "--save-selection",
        default="order",
        choices=["order", "blurriest"],
        help="Choose which evaluated samples are saved first when save-image-limit is set.",
    )
    parser.add_argument("--skip-save-gt", action="store_true")
    args = parser.parse_args()

    data_cfg = load_config(args.dataset_config)
    model_cfg = load_config(args.model_config)
    split_cfg = load_config(args.split)
    records = load_records(args.index)
    valid_sample_ids = load_valid_sample_ids(args.validation_report)
    split_ids = set(split_cfg.get(args.split_name, []))
    target_sample_ids = split_ids & valid_sample_ids if valid_sample_ids is not None else split_ids
    eval_records = filter_records(records, dataset_name=args.dataset_name, sample_ids=target_sample_ids)
    if args.save_selection == "blurriest":
        eval_records = sorted(eval_records, key=lambda record: (-record.level, record.clarity_score))
    eval_records = eval_records[: args.max_samples] if args.max_samples > 0 else eval_records

    image_mode = resolve_image_mode(model_cfg, data_cfg)
    normalize_mode = resolve_normalize_mode(data_cfg)
    save_images_dir = Path(args.save_images_dir) if args.save_images_dir else None
    if save_images_dir is not None:
        save_images_dir.mkdir(parents=True, exist_ok=True)

    psnr_values: list[float] = []
    ssim_values: list[float] = []
    pff_values: list[float] = []
    edge_values: list[float] = []
    texture_values: list[float] = []
    contrast_values: list[float] = []
    sample_rows: list[dict] = []
    saved_count = 0

    for record in eval_records:
        input_array = read_image(record.image_path, image_mode)
        target_array = read_image(record.gt_path, image_mode)
        input_array, target_array = align_image_pair(input_array, target_array)

        input_image = _array_to_image(input_array, image_mode)
        output_image = _restore_with_method(input_image, args.method)
        output_array = np.asarray(output_image)
        output_array, target_array = align_image_pair(output_array, target_array)
        input_array, _ = align_image_pair(input_array, output_array)

        output_tensor = _array_to_tensor(output_array, normalize_mode)
        target_tensor = _array_to_tensor(target_array, normalize_mode)
        psnr = compute_psnr(output_tensor, target_tensor)
        ssim = compute_ssim(output_tensor, target_tensor)
        pff = compute_pathology_feature_fidelity(output_tensor, target_tensor, return_components=True)

        sample_dir = None
        input_path = None
        output_path = None
        target_path = None
        should_save = save_images_dir is not None and (args.save_image_limit <= 0 or saved_count < args.save_image_limit)
        if should_save:
            safe_stem = _safe_stem(record.sample_id, record.image_name)
            sample_dir = save_images_dir / safe_stem
            sample_dir.mkdir(parents=True, exist_ok=True)
            input_path = sample_dir / "input.png"
            output_path = sample_dir / "prediction.png"
            input_image.save(input_path)
            tensor_to_image(output_tensor, image_mode=image_mode).save(output_path)
            if not args.skip_save_gt:
                target_path = sample_dir / "gt.png"
                _array_to_image(target_array, image_mode).save(target_path)
            saved_count += 1

        psnr_values.append(psnr)
        ssim_values.append(ssim)
        pff_values.append(pff["pathology_feature_fidelity"])
        edge_values.append(pff["edge_fidelity"])
        texture_values.append(pff["texture_fidelity"])
        contrast_values.append(pff["contrast_fidelity"])
        sample_rows.append(
            {
                "sample_id": record.sample_id,
                "image_name": record.image_name,
                "level": record.level,
                "clarity_score": record.clarity_score,
                "psnr": psnr,
                "ssim": ssim,
                **pff,
                "sample_dir": str(sample_dir) if sample_dir else None,
                "input_path": str(input_path) if input_path else None,
                "prediction_path": str(output_path) if output_path else None,
                "gt_path": str(target_path) if target_path else None,
            }
        )

    count = max(len(sample_rows), 1)
    metrics = {
        "method": args.method,
        "split": args.split_name,
        "num_samples": len(sample_rows),
        "saved_images_dir": str(save_images_dir) if save_images_dir else None,
        "saved_image_count": saved_count,
        "psnr": sum(psnr_values) / count if sample_rows else None,
        "ssim": sum(ssim_values) / count if sample_rows else None,
        "pathology_feature_fidelity": sum(pff_values) / count if sample_rows else None,
        "edge_fidelity": sum(edge_values) / count if sample_rows else None,
        "texture_fidelity": sum(texture_values) / count if sample_rows else None,
        "contrast_fidelity": sum(contrast_values) / count if sample_rows else None,
        "samples": sample_rows,
    }
    write_json(metrics, args.report_out)
    print(metrics)


if __name__ == "__main__":
    main()
