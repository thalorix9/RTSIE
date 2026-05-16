from __future__ import annotations

from pathlib import Path
import json
from typing import Any


def _load_with_yaml(text: str) -> Any:
    try:
        import yaml  # type: ignore
    except ModuleNotFoundError:
        return json.loads(text)
    return yaml.safe_load(text)


def load_config(path: str | Path) -> Any:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    return _load_with_yaml(text)


def save_config(data: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
    return path

