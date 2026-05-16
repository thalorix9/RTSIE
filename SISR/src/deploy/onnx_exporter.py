from __future__ import annotations

from pathlib import Path
import torch


def export_onnx(
    model,
    output_path: str | Path,
    input_shape: tuple[int, int, int, int] | None = None,
    input_name: str = "input",
    output_name: str = "output",
    opset: int = 17,
    dynamic_batch: bool = True,
    dynamic_spatial: bool = False,
):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if input_shape is None:
        in_channels = getattr(getattr(model, "stem", None), "in_channels", 3)
        input_shape = (1, in_channels, 384, 384)
    dummy_input = torch.randn(*input_shape)
    dynamic_axes = None
    if dynamic_batch or dynamic_spatial:
        input_axes: dict[int, str] = {}
        output_axes: dict[int, str] = {}
        if dynamic_batch:
            input_axes[0] = "batch"
            output_axes[0] = "batch"
        if dynamic_spatial:
            input_axes[2] = "height"
            input_axes[3] = "width"
            output_axes[2] = "height"
            output_axes[3] = "width"
        dynamic_axes = {input_name: input_axes, output_name: output_axes}
    model.eval()
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=[input_name],
        output_names=[output_name],
        opset_version=opset,
        dynamic_axes=dynamic_axes,
        dynamo=False,
    )
    return output_path
