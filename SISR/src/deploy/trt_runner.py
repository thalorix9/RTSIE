from __future__ import annotations


class TensorRTRunner:
    def __init__(self, engine_path: str) -> None:
        self.engine_path = engine_path
        try:
            import tensorrt  # noqa: F401
        except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("TensorRT is not installed in the current environment") from exc

    def infer(self, _inputs):
        raise NotImplementedError("TensorRT runtime wiring is project-specific and left as an integration step.")

