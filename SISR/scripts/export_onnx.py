from __future__ import annotations

import argparse
from pathlib import Path
import torch

from _bootstrap import bootstrap

PROJECT_ROOT = bootstrap()

from deploy.onnx_exporter import export_onnx  # noqa: E402
from engine.checkpoint import load_checkpoint  # noqa: E402
from models.registry import build_model  # noqa: E402
from utils.config import load_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(PROJECT_ROOT / "artifacts" / "exports" / "quality_15ms_best_batched.onnx"))
    parser.add_argument("--model-config", default=str(PROJECT_ROOT / "configs" / "model" / "rtsie_quality_15ms.yaml"))
    parser.add_argument("--checkpoint", default=str(PROJECT_ROOT / "artifacts" / "checkpoints" / "best.pt"))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--static-batch", action="store_true", help="Export a fixed-batch ONNX model")
    parser.add_argument("--dynamic-spatial", action="store_true", help="Allow dynamic height and width in the ONNX graph")
    args = parser.parse_args()

    model = build_model(**load_config(args.model_config))
    if args.checkpoint:
        checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
    in_channels = int(getattr(getattr(model, "stem", None), "in_channels", 3))
    output_path = export_onnx(
        model,
        Path(args.output),
        input_shape=(args.batch_size, in_channels, args.height, args.width),
        opset=args.opset,
        dynamic_batch=not args.static_batch,
        dynamic_spatial=args.dynamic_spatial,
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Exported -> {output_path}")


if __name__ == "__main__":
    main()
