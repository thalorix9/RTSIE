# RTSIE 病理图像实时增强项目

本仓库是毕业设计项目的代码交付版，面向病理多焦层图像的伪真值构建、单图实时增强模型训练，以及 ONNX 便携推理部署。

项目由三部分组成：

- `MISR/`：多焦层图像配准、清晰度评价、置信度引导融合和伪真值生成。
- `SISR/`：基于伪真值监督的单图实时增强模型训练、评估、推理和导出。
- `Release_pack/`：面向普通电脑使用的独立 ONNX 推理包，包含命令行和图形界面。

完整实现说明、运行流程、数据组织和归档方式见 [项目说明.md](项目说明.md)。

## 快速开始

建议使用 Python 3.10 或更高版本。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r SISR\requirements.txt
```

构建训练索引并校验数据：

```powershell
python SISR\scripts\build_index.py --dataset-root .\Dataset --output artifacts\indices\index.json
python SISR\scripts\check_dataset.py --dataset-root .\Dataset --report artifacts\reports\validation.json
```

运行当前推荐的三阶段训练：

```powershell
python SISR\scripts\train_curriculum.py `
  --model-config SISR\configs\model\rtsie_quality_15ms.yaml `
  --curriculum-config SISR\configs\train\three_stage_curriculum_quality_15ms.json `
  --dataset-name MultiLayerImages-1 `
  --validation-report artifacts\reports\validation.json `
  --index artifacts\indices\index.json `
  --split artifacts\indices\split_valid_ml1.json `
  --history-out artifacts\reports\quality_15ms_history.json
```

## 便携推理包

进入 `Release_pack` 后可安装环境并启动界面：

```bat
setup_env.bat
run_gui.bat
```

命令行推理示例：

```bat
run_infer.bat test_data outputs
run_infer.bat test_data outputs gpu 8
```

## 数据说明

大体积实验数据不放入 GitHub 仓库，包括：

- `Dataset/`：原始多焦层图像、ML 输入图和伪真值 GT。
- `artifacts/`：训练历史、评估报告、实验归档、导出模型和图表素材。
- `paper_m/`：论文正文草稿、章节图表和汇报素材。
- `Release_pack/test_data/`：便携推理包的展示样例数据。
- `.venv/`、`Release_pack/.venv/`、`outputs/`、`__pycache__/`：可重新生成的本地环境或缓存。

项目结束后，实验数据已按目录分卷压缩保存；GitHub 仓库只保留源码、配置、轻量模型和说明文档。
