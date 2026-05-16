from __future__ import annotations

import argparse

from _bootstrap import bootstrap

PROJECT_ROOT = bootstrap()

from data.index_builder import build_index, save_index  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default=str(PROJECT_ROOT.parent / "Dataset"))
    parser.add_argument("--output", default=str(PROJECT_ROOT / "artifacts" / "indices" / "index.json"))
    args = parser.parse_args()

    records = build_index(args.dataset_root)
    save_index(records, args.output)
    print(f"Indexed {len(records)} single-image samples -> {args.output}")


if __name__ == "__main__":
    main()

