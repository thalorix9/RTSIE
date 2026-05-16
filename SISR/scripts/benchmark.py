from __future__ import annotations

import argparse
import torch

from _bootstrap import bootstrap

PROJECT_ROOT = bootstrap()

from metrics.complexity import complexity_report  # noqa: E402
from metrics.latency import benchmark_latency  # noqa: E402
from models.registry import build_model  # noqa: E402
from utils.config import load_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-config", default=str(PROJECT_ROOT / "configs" / "model" / "rt_sie_lite_12m.yaml"))
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()

    model_cfg = load_config(args.model_config)
    model = build_model(**model_cfg).to(args.device)
    in_channels = int(model_cfg.get("in_channels", 3))
    sample = torch.randn(1, in_channels, args.height, args.width, device=args.device)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
        sample = sample.to(memory_format=torch.channels_last)
    print(complexity_report(model))
    print(
        benchmark_latency(
            model,
            sample,
            warmup=args.warmup,
            runs=args.runs,
            amp=args.amp,
        )
    )


if __name__ == "__main__":
    main()
