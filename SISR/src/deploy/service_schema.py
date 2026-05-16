from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class InferenceRequest:
    image_path: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class InferenceResponse:
    output_path: str
    elapsed_ms: float
    model_version: str

    def to_dict(self) -> dict:
        return asdict(self)
