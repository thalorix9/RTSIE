from __future__ import annotations

import argparse
import random

from _bootstrap import bootstrap

PROJECT_ROOT = bootstrap()

from data.dataset import load_records  # noqa: E402
from utils.io import write_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default=str(PROJECT_ROOT / "artifacts" / "indices" / "index.json"))
    parser.add_argument("--output", default=str(PROJECT_ROOT / "artifacts" / "indices" / "split.json"))
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = load_records(args.index)
    sample_ids = sorted({record.sample_id for record in records})
    rng = random.Random(args.seed)
    rng.shuffle(sample_ids)

    train_cut = int(len(sample_ids) * args.train_ratio)
    val_cut = train_cut + int(len(sample_ids) * args.val_ratio)
    split = {
        "train": sample_ids[:train_cut],
        "val": sample_ids[train_cut:val_cut],
        "test": sample_ids[val_cut:],
    }
    write_json(split, args.output)
    print(f"Saved region split -> {args.output}")


if __name__ == "__main__":
    main()

