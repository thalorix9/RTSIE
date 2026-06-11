from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort

from infer_onnx import configure_cuda_dll_paths, resolve_tile_batch_size


APP_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BATCHED_MODEL = APP_ROOT / "model" / "quality_15ms_best_batched.onnx"
DEFAULT_LEGACY_MODEL = APP_ROOT / "model" / "quality_15ms_best.onnx"
DEFAULT_MODEL = DEFAULT_BATCHED_MODEL if DEFAULT_BATCHED_MODEL.exists() else DEFAULT_LEGACY_MODEL


def main() -> None:
    print("ONNX Runtime:", ort.__version__)
    dll_dirs = configure_cuda_dll_paths()
    if dll_dirs:
        print("NVIDIA DLL dirs:")
        for dll_dir in dll_dirs:
            print(f"  {dll_dir}")
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls(directory="")
            print("preload_dlls: ok")
        except Exception as exc:
            print(f"preload_dlls: failed: {exc}")
    available = ort.get_available_providers()
    print("Available providers:", ", ".join(available))

    if "CUDAExecutionProvider" not in available:
        print("GPU status: NOT AVAILABLE")
        print("GUI can still run, but selecting GPU will fall back to CPU.")
        return

    session_options = ort.SessionOptions()
    session_options.log_severity_level = 3
    session = ort.InferenceSession(
        str(DEFAULT_MODEL),
        sess_options=session_options,
        providers=[
            (
                "CUDAExecutionProvider",
                {
                    "device_id": 0,
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "cudnn_conv_use_max_workspace": "1",
                    "do_copy_in_default_stream": "1",
                },
            ),
            "CPUExecutionProvider",
        ],
    )
    if hasattr(session, "disable_fallback"):
        session.disable_fallback()
    print("Session providers:", ", ".join(session.get_providers()))
    if "CUDAExecutionProvider" not in session.get_providers():
        print("GPU status: provider available but session did not enable CUDA")
        return

    print("Model:", DEFAULT_MODEL)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    batch_size = resolve_tile_batch_size(session, 2)
    dummy = np.zeros((batch_size, 3, 384, 384), dtype=np.float32)
    try:
        timings_ms: list[float] = []
        output = None
        for _ in range(4):
            start = perf_counter()
            output = session.run([output_name], {input_name: dummy})[0]
            timings_ms.append((perf_counter() - start) * 1000.0)
    except Exception as exc:
        print("GPU status: CUDA PROVIDER FAILED DURING INFERENCE")
        print(exc)
        return

    print("Warmup output shape:", output.shape if output is not None else "unknown")
    print("Inference timings ms:", ", ".join(f"{timing:.2f}" for timing in timings_ms))
    if len(timings_ms) > 1:
        print(f"Steady timing ms: {min(timings_ms[1:]):.2f}")
    print("GPU status: OK")


if __name__ == "__main__":
    main()
