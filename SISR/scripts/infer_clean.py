from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch

from _bootstrap import bootstrap

PROJECT_ROOT = bootstrap()

from engine.checkpoint import load_checkpoint  # noqa: E402
from infer.pipeline import SISRInferencePipeline  # noqa: E402
from models.registry import build_model  # noqa: E402
from utils.config import load_config  # noqa: E402
from utils.runtime import resolve_image_mode, resolve_normalize_mode  # noqa: E402


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def _iter_images(input_path: Path, recursive: bool) -> list[Path]:
    if input_path.is_file():
        return [input_path] if input_path.suffix.lower() in IMAGE_EXTS else []
    pattern = "**/*" if recursive else "*"
    return sorted(path for path in input_path.glob(pattern) if path.is_file() and path.suffix.lower() in IMAGE_EXTS)


def _output_path_for(image_path: Path, input_path: Path, output_dir: Path, suffix: str) -> Path:
    if input_path.is_file():
        stem = image_path.stem
        return output_dir / f"{stem}{suffix}.png"
    relative = image_path.relative_to(input_path)
    return output_dir / relative.with_suffix(".png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean image-only SISR inference without GT or metrics.")
    parser.add_argument("--input", required=True, help="Input image or directory")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "artifacts" / "reports" / "clean_infer"))
    parser.add_argument("--checkpoint", default=str(PROJECT_ROOT / "artifacts" / "checkpoints" / "last.pt"))
    parser.add_argument("--model-config", default=str(PROJECT_ROOT / "configs" / "model" / "rtsie_quality_15ms.yaml"))
    parser.add_argument("--dataset-config", default=str(PROJECT_ROOT / "configs" / "data" / "dataset.yaml"))
    parser.add_argument("--tile-size", type=int, default=2048)
    parser.add_argument("--overlap", type=int, default=128)
    parser.add_argument("--tile-batch-size", type=int, default=1, help="Number of tiles inferred in one model forward pass")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--suffix", default="")
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = _iter_images(input_path, args.recursive)
    if not image_paths:
        raise SystemExit(f"No supported images found: {input_path}")

    model_cfg = load_config(args.model_config)
    data_cfg = load_config(args.dataset_config)
    model = build_model(**model_cfg).to(args.device)
    checkpoint = load_checkpoint(args.checkpoint, map_location=args.device)
    model.load_state_dict(checkpoint["model"])
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)

    pipeline = SISRInferencePipeline(
        model,
        tile_size=args.tile_size,
        overlap=args.overlap,
        tile_batch_size=args.tile_batch_size,
        device=args.device,
        image_mode=resolve_image_mode(model_cfg, data_cfg),
        normalize_mode=resolve_normalize_mode(data_cfg),
        channels_last=args.channels_last,
    )

    start = time.perf_counter()
    per_image_times: list[float] = []
    with torch.inference_mode():
        for image_path in image_paths:
            image_start = time.perf_counter()
            if args.amp and args.device.startswith("cuda"):
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    output = pipeline.infer_image(str(image_path))
            else:
                output = pipeline.infer_image(str(image_path))
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            output_path = _output_path_for(image_path, input_path, output_dir, args.suffix)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output.save(output_path)
            elapsed = time.perf_counter() - image_start
            per_image_times.append(elapsed)
            print(f"[infer] {image_path} -> {output_path} {elapsed:.3f}s", flush=True)

    total = time.perf_counter() - start
    count = len(per_image_times)
    avg = total / max(count, 1)
    print(
        {
            "count": count,
            "total_seconds": total,
            "avg_seconds": avg,
            "output_dir": str(output_dir),
            "device": args.device,
            "tile_size": args.tile_size,
            "overlap": args.overlap,
            "tile_batch_size": args.tile_batch_size,
            "amp": args.amp,
            "channels_last": args.channels_last,
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
