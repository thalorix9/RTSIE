# SISR Portable Release

这是一个独立推理包，不依赖原始训练工程 `D:\G\SISR`。发布包只保留调用模型、图形界面、默认 ONNX 模型和测试展示数据；运行环境 `.venv` 和输出目录 `outputs` 由脚本在目标设备上重新生成。

## 目录结构

```text
app/
  gui.py
  infer_onnx.py
  check_gpu.py
  requirements.txt
  requirements-gpu.txt
model/
  quality_15ms_best.onnx
  quality_15ms_best_batched.onnx
test_data/
  manifest.json
  */originals/*.jpg
  */pseudo_gt.png
setup_env.bat
setup_env_gpu.bat
run_gui.bat
run_infer.bat
```

## 环境安装

目标设备需要先安装 Python 3.10 或更新版本。

CPU 环境：

```bat
setup_env.bat
```

GPU 环境：

```bat
setup_env_gpu.bat
```

GPU 环境只要求目标设备有 NVIDIA 显卡和可用驱动。CUDA/cuDNN 运行库会通过 `onnxruntime-gpu[cuda,cudnn]` 安装到本目录的 `.venv` 内，不会写入系统 CUDA 目录。

安装后可以检查 GPU：

```bat
.venv\Scripts\python.exe app\check_gpu.py
```

看到 `GPU status: OK` 才说明界面里的 GPU 选项真正可用。

## 图形界面

启动界面：

```bat
run_gui.bat
```

界面支持拖入图片或文件夹，也可以手动输入输入路径；选择输出目录后，先扫描确认待转换图片，再点击开始转换。默认跳过 `pseudo_gt.png` 和 `gt.png`，只把原图作为模型输入。

默认模型是 `model\quality_15ms_best_batched.onnx`，支持一次推理多个 tile。界面里的 `Batch` 表示每次 ONNXRuntime 调用合并推理的 tile 数，显存充足时可以调大，例如 4、8 或 16。若选择旧的固定 batch 模型，程序会自动回退到 Batch=1。

模型会自动扫描 `model\**\*.onnx`。后续导出的其他 ONNX 模型可以放到 `model` 的任意子文件夹里，然后在界面点击刷新即可选择。

## 命令行调用

转换单张图片或整个文件夹：

```bat
run_infer.bat INPUT_IMAGE_OR_DIR [OUTPUT_DIR] [cpu|gpu] [TILE_BATCH_SIZE]
```

例如：

```bat
run_infer.bat test_data outputs
```

GPU 命令行调用：

```bat
run_infer.bat test_data outputs gpu 8
```

也可以直接调用 Python 脚本：

```bat
.venv\Scripts\python.exe app\infer_onnx.py INPUT_IMAGE_OR_DIR --output-dir outputs --recursive --device gpu --tile-batch-size 8
```

## 可删除内容

以下内容是运行时生成的，不属于发布包核心内容：

```text
.venv/
outputs/
__pycache__/
*.pyc
```

删除后可以通过安装脚本和推理脚本重新生成。
