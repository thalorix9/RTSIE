from __future__ import annotations

import argparse
import os
from pathlib import Path
import site
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
REFERENCE_IMAGE_NAMES = {"pseudo_gt.png", "gt.png"}
_DLL_DIRECTORY_HANDLES = []
APP_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BATCHED_MODEL = APP_ROOT / "model" / "quality_15ms_best_batched.onnx"
DEFAULT_LEGACY_MODEL = APP_ROOT / "model" / "quality_15ms_best.onnx"
DEFAULT_MODEL = DEFAULT_BATCHED_MODEL if DEFAULT_BATCHED_MODEL.exists() else DEFAULT_LEGACY_MODEL


def _site_package_dirs() -> list[Path]:
    dirs: list[Path] = []
    for raw_path in site.getsitepackages() + [site.getusersitepackages()]:
        if raw_path:
            dirs.append(Path(raw_path))
    dirs.append(Path(sys.prefix) / "Lib" / "site-packages")
    unique_dirs: list[Path] = []
    seen: set[Path] = set()
    for path in dirs:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if resolved not in seen and resolved.exists():
            seen.add(resolved)
            unique_dirs.append(resolved)
    return unique_dirs


def configure_cuda_dll_paths() -> list[Path]:
    dll_dirs: list[Path] = []
    for site_packages in _site_package_dirs():
        nvidia_root = site_packages / "nvidia"
        if not nvidia_root.exists():
            continue
        dll_dirs.extend(path for path in nvidia_root.glob("*\\bin") if path.is_dir())

    for dll_dir in dll_dirs:
        dll_dir_text = str(dll_dir)
        if hasattr(os, "add_dll_directory"):
            try:
                _DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(dll_dir_text))
            except OSError:
                pass
        current_path = os.environ.get("PATH", "")
        path_parts = current_path.split(os.pathsep) if current_path else []
        if dll_dir_text not in path_parts:
            os.environ["PATH"] = dll_dir_text + os.pathsep + current_path
    return dll_dirs


def is_supported_input(path: Path, include_reference_images: bool = False) -> bool:
    if path.suffix.lower() not in IMAGE_EXTS:
        return False
    if not include_reference_images and path.name.lower() in REFERENCE_IMAGE_NAMES:
        return False
    return True


def iter_images(input_path: Path, recursive: bool, include_reference_images: bool = False) -> list[Path]:
    if input_path.is_file():
        return [input_path] if is_supported_input(input_path, include_reference_images) else []
    pattern = "**/*" if recursive else "*"
    return sorted(
        path
        for path in input_path.glob(pattern)
        if path.is_file() and is_supported_input(path, include_reference_images)
    )


def compute_starts(size: int, tile_size: int, overlap: int) -> list[int]:
    if size <= tile_size:
        return [0]
    step = max(tile_size - overlap, 1)
    starts = list(range(0, size - tile_size + 1, step))
    last = size - tile_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def pad_image(array: np.ndarray, tile_size: int) -> tuple[np.ndarray, tuple[int, int]]:
    height, width, _ = array.shape
    padded_height = max(height, tile_size)
    padded_width = max(width, tile_size)
    pad_height = padded_height - height
    pad_width = padded_width - width
    if pad_height == 0 and pad_width == 0:
        return array, (height, width)
    padded = np.pad(array, ((0, pad_height), (0, pad_width), (0, 0)), mode="edge")
    return padded, (height, width)


def load_rgb(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    return np.asarray(image, dtype=np.float32) / 255.0


def save_rgb(array: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.clip(array, 0.0, 1.0)
    image = (image * 255.0).round().astype(np.uint8)
    Image.fromarray(image, mode="RGB").save(path)


def resolve_tile_batch_size(session: ort.InferenceSession, requested: int) -> int:
    if requested < 1:
        raise ValueError("tile_batch_size must be >= 1")
    input_shape = session.get_inputs()[0].shape
    batch_dim = input_shape[0] if input_shape else None
    if isinstance(batch_dim, int) and requested > 1:
        return 1
    return requested


def _run_tile_batch(
    session: ort.InferenceSession,
    input_name: str,
    output_name: str,
    nchw_tiles: list[np.ndarray],
    positions: list[tuple[int, int]],
    output: np.ndarray,
    weights: np.ndarray,
) -> None:
    if not nchw_tiles:
        return
    batch = np.concatenate(nchw_tiles, axis=0)
    predictions = session.run([output_name], {input_name: batch})[0]
    for pred, (top, left) in zip(predictions, positions):
        hwc = np.transpose(pred, (1, 2, 0))
        tile_height, tile_width, _ = hwc.shape
        output[top : top + tile_height, left : left + tile_width, :] += hwc
        weights[top : top + tile_height, left : left + tile_width, :] += 1.0


def infer_array(
    session: ort.InferenceSession,
    array: np.ndarray,
    tile_size: int,
    overlap: int,
    tile_batch_size: int = 1,
) -> np.ndarray:
    padded, original_shape = pad_image(array, tile_size)
    height, width, _ = padded.shape
    output = np.zeros_like(padded, dtype=np.float32)
    weights = np.zeros((height, width, 1), dtype=np.float32)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    tile_batch_size = resolve_tile_batch_size(session, tile_batch_size)
    nchw_tiles: list[np.ndarray] = []
    positions: list[tuple[int, int]] = []

    for top in compute_starts(height, tile_size, overlap):
        for left in compute_starts(width, tile_size, overlap):
            tile = padded[top : top + tile_size, left : left + tile_size, :]
            nchw = np.transpose(tile, (2, 0, 1))[None, ...].astype(np.float32)
            nchw_tiles.append(nchw)
            positions.append((top, left))
            if len(nchw_tiles) >= tile_batch_size:
                _run_tile_batch(session, input_name, output_name, nchw_tiles, positions, output, weights)
                nchw_tiles.clear()
                positions.clear()
    _run_tile_batch(session, input_name, output_name, nchw_tiles, positions, output, weights)

    restored = output / np.maximum(weights, 1.0)
    original_height, original_width = original_shape
    return restored[:original_height, :original_width, :]


def output_path_for(image_path: Path, input_path: Path, output_dir: Path) -> Path:
    if input_path.is_file():
        return output_dir / f"{image_path.stem}_restored.png"
    relative = image_path.relative_to(input_path)
    return output_dir / relative.with_suffix(".png")


def build_session(model_path: Path, device: str) -> ort.InferenceSession:
    if device == "gpu":
        configure_cuda_dll_paths()
    if device == "gpu" and hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls(directory="")
        except Exception:
            pass
    available = ort.get_available_providers()
    if device == "gpu" and "CUDAExecutionProvider" in available:
        cuda_options = {
            "device_id": 0,
            "cudnn_conv_algo_search": "HEURISTIC",
            "cudnn_conv_use_max_workspace": "1",
            "do_copy_in_default_stream": "1",
        }
        providers = [("CUDAExecutionProvider", cuda_options), "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]
    session_options = ort.SessionOptions()
    session_options.log_severity_level = 3
    session = ort.InferenceSession(str(model_path), sess_options=session_options, providers=providers)
    if device == "gpu" and hasattr(session, "disable_fallback"):
        session.disable_fallback()
    return session


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone ONNX inference for the SISR restoration model.")
    parser.add_argument("input", help="Input image or image directory.")
    parser.add_argument("--output-dir", default="outputs", help="Directory for restored PNG images.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--tile-size", type=int, default=384)
    parser.add_argument("--overlap", type=int, default=32)
    parser.add_argument("--tile-batch-size", type=int, default=4, help="Number of tiles inferred in one ONNXRuntime call")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--include-reference-images", action="store_true")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    image_paths = iter_images(input_path, args.recursive, args.include_reference_images)
    if not image_paths:
        raise SystemExit(f"No supported images found: {input_path}")

    session = build_session(Path(args.model), args.device)
    providers = session.get_providers()
    print(f"Providers: {', '.join(providers)}")
    if args.device == "gpu" and "CUDAExecutionProvider" not in providers:
        print("Warning: GPU requested but CUDAExecutionProvider is unavailable; using CPU.")
    tile_batch_size = resolve_tile_batch_size(session, args.tile_batch_size)
    if tile_batch_size != args.tile_batch_size:
        print("Warning: the selected ONNX model has a fixed batch dimension; using tile_batch_size=1.")
    for image_path in image_paths:
        array = load_rgb(image_path)
        restored = infer_array(session, array, args.tile_size, args.overlap, tile_batch_size=tile_batch_size)
        output_path = output_path_for(image_path, input_path, output_dir)
        save_rgb(restored, output_path)
        print(f"{image_path} -> {output_path}")

    print(f"Done. {len(image_paths)} image(s) saved to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
