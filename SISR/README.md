# SISR

RGB pathology image restoration project for the workspace layout:

```text
Dataset/{dataset}/{subset}/{region}/ML + GT
```

The current production path focuses on same-size image restoration rather than explicit x2/x4 super-resolution. Inputs and outputs are RGB by default.

## Main Capabilities

- Build dataset indices from `ML` images and pseudo GT.
- Validate `GT/pseudo_gt.png` and `GT/meta.json`.
- Train with three-stage curriculum learning.
- Resume interrupted training safely.
- Evaluate with PSNR, SSIM, and pathology feature fidelity.
- Run tiled inference for large pathology images.
- Benchmark latency and export ONNX.
- Archive and compare experiments without overwriting trained models.

## Project Layout

- `configs/`: data, model, training, scheduler, loss, and inference configs.
- `scripts/`: command-line entry points for data, training, validation, inference, export, benchmark, archive, and comparison.
- `src/`: core implementation modules.
- `docs/`: user-facing documentation.
- `artifacts/`: project-side long-lived outputs such as checkpoints and ONNX exports.

Workspace-level runtime outputs are usually written to:

- `D:\G\artifacts\indices`
- `D:\G\artifacts\reports`
- `D:\G\artifacts\experiments`

## Recommended Model

For the current target of roughly 15 ms per 384x384 RGB patch while improving quality, use:

```text
SISR\configs\model\rtsie_quality_15ms.yaml
SISR\configs\train\three_stage_curriculum_quality_15ms.json
```

## Quick Start

Run from `D:\G`.

```powershell
python SISR/scripts/build_index.py --dataset-root .\Dataset --output artifacts\indices\index.json
python SISR/scripts/check_dataset.py --dataset-root .\Dataset --report artifacts\reports\validation.json
python SISR/scripts/train_curriculum.py --model-config SISR\configs\model\rtsie_quality_15ms.yaml --curriculum-config SISR\configs\train\three_stage_curriculum_quality_15ms.json --dataset-name MultiLayerImages-1 --validation-report artifacts\reports\validation.json --index artifacts\indices\index.json --split artifacts\indices\split_valid_ml1.json --history-out artifacts\reports\quality_15ms_history.json
```

## Documentation

- Run guide: [docs/运行文档.md](docs/运行文档.md)
- Module guide: [docs/项目模块说明.md](docs/项目模块说明.md)
- Algorithm architecture: [docs/算法架构.md](docs/算法架构.md)
- Paper-style method chapter: [docs/算法方法_论文版.md](docs/算法方法_论文版.md)
- Millisecond inference plan: [docs/毫秒级推理方案.md](docs/毫秒级推理方案.md)
- Experiment comparison and data saving: [docs/对比实验与数据保存.md](docs/对比实验与数据保存.md)
