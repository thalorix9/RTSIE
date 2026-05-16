from __future__ import annotations

import argparse

from _bootstrap import bootstrap

PROJECT_ROOT = bootstrap()

from data.parser import iter_region_dirs  # noqa: E402
from data.validator import validate_region_dir  # noqa: E402
from utils.io import write_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default=str(PROJECT_ROOT.parent / "Dataset"))
    parser.add_argument("--report", default=str(PROJECT_ROOT / "artifacts" / "reports" / "validation.json"))
    args = parser.parse_args()

    results = [validate_region_dir(region_dir).to_dict() for region_dir in iter_region_dirs(args.dataset_root)]
    invalid_count = sum(1 for result in results if not result["valid"])
    write_json(results, args.report)
    print(f"Validated {len(results)} regions, invalid={invalid_count}, report={args.report}")


if __name__ == "__main__":
    main()

