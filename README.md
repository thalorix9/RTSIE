# Pathology Image Restoration Workspace

本仓库整理自 `D:\G` 工作区，面向病理多焦层图像的伪真值构建、单图实时增强模型训练与 ONNX 推理部署。

## 项目主线

- `MISR`：多焦层图像预处理、配准、清晰度评价、融合与伪真值生成。
- `SISR`：基于伪真值的单图增强/恢复模型训练、评估、推理、导出与部署。
- `sisr_portable_release`：可独立运行的 ONNX 推理发布包代码与轻量模型文件。

完整的本地工作区说明见 [项目说明.md](项目说明.md)。

## 仓库目录

```text
MISR/                    多焦图像融合与伪真值生成代码
SISR/                    单图增强模型训练、验证、推理与部署代码
sisr_portable_release/   独立推理发布包代码
项目说明.md              本地工作区结构、清理记录和维护建议
```

以下内容体积较大或可再生成，默认不上传 GitHub：

- `Dataset/`：原始多焦层数据和伪真值数据。
- `artifacts/`：训练权重、实验报告、导出模型和图表素材。
- `综合/`：论文报告材料和大尺寸图表。
- `.venv/`、`**/.venv/`：虚拟环境。
- `MISR/outputs/`、`sisr_portable_release/outputs/`：运行输出。
- `sisr_portable_release/test_data/`：大体积测试样例。

## 快速开始

建议使用 Python 3.10 或更高版本。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r SISR\requirements.txt
```

构建数据索引：

```powershell
python SISR\scripts\build_index.py --dataset-root .\Dataset --output artifacts\indices\index.json
```

校验数据集：

```powershell
python SISR\scripts\check_dataset.py --dataset-root .\Dataset --report artifacts\reports\validation.json
```

三阶段课程学习训练：

```powershell
python SISR\scripts\train_curriculum.py --model-config SISR\configs\model\rtsie_quality_15ms.yaml --curriculum-config SISR\configs\train\three_stage_curriculum_quality_15ms.json --dataset-name MultiLayerImages-1 --validation-report artifacts\reports\validation.json --index artifacts\indices\index.json --split artifacts\indices\split_valid_ml1.json --history-out artifacts\reports\quality_15ms_history.json
```

## 便携推理包

进入 `sisr_portable_release` 后可运行：

```bat
setup_env.bat
run_gui.bat
run_infer.bat test_data outputs
```

GPU 推理示例：

```bat
setup_env_gpu.bat
run_infer.bat test_data outputs gpu 8
```

## 维护建议

- 源码、配置和说明文档适合放入 Git。
- 数据集、训练 checkpoint、实验报告和论文图表建议使用外部数据盘、压缩归档、Release 附件或模型仓库管理。
- 如果需要复现实验，请先恢复 `Dataset/` 和 `artifacts/indices/` 等本地数据资产。
