from __future__ import annotations

import argparse
from pathlib import Path
import torch

from _bootstrap import bootstrap

PROJECT_ROOT = bootstrap()

from engine.checkpoint import load_checkpoint  # noqa: E402
from infer.pipeline import SISRInferencePipeline  # noqa: E402
from models.registry import build_model  # noqa: E402
from utils.config import load_config  # noqa: E402
from utils.runtime import resolve_image_mode, resolve_normalize_mode  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", default=str(PROJECT_ROOT / "artifacts" / "reports" / "infer_image.png"))
    parser.add_argument("--checkpoint", default=str(PROJECT_ROOT / "artifacts" / "checkpoints" / "best.pt"))
    parser.add_argument("--model-config", default=str(PROJECT_ROOT / "configs" / "model" / "rt_sie_lite_12m.yaml"))
    parser.add_argument("--dataset-config", default=str(PROJECT_ROOT / "configs" / "data" / "dataset.yaml"))
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--overlap", type=int, default=128)
    parser.add_argument("--tile-batch-size", type=int, default=1, help="Number of tiles inferred in one model forward pass")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model_cfg = load_config(args.model_config)
    data_cfg = load_config(args.dataset_config)
    model = build_model(**model_cfg)
    checkpoint_path = Path(args.checkpoint)
    if checkpoint_path.exists():
        checkpoint = load_checkpoint(checkpoint_path, map_location=args.device)
        model.load_state_dict(checkpoint["model"])

    pipeline = SISRInferencePipeline(
        model,
        tile_size=args.tile_size,
        overlap=args.overlap,
        tile_batch_size=args.tile_batch_size,
        device=args.device,
        image_mode=resolve_image_mode(model_cfg, data_cfg),
        normalize_mode=resolve_normalize_mode(data_cfg),
    )
    output = pipeline.infer_image(args.image)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.save(output_path)
    print(f"Saved -> {output_path}")


if __name__ == "__main__":
    main()
