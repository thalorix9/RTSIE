# GT `meta.json` 字段说明

本文档说明 `Dataset/{dataset}/{subset}/{region}/GT/meta.json` 中各字段的来源、含义和常见解释方式。  
当前字段由 `06_build_pseudo_gt.py` 在导出伪 GT 时生成，主要来自：

- `04_compute_focus_map.py`
- `05_run_fusion.py`
- `06_build_pseudo_gt.py`
- `src/fusion/build_pseudo_gt.py`
- `src/qc/artifact_check.py`
- `src/qc/evaluation_metrics.py`
- `src/qc/reviewer.py`

## 1. 顶层字段

### `primary_method`
- 类型：`string`
- 含义：当前样本最终采用的主候选方法名。
- 当前常见值：`confidence_guided_pyramid`
- 解释：`pseudo_gt.png` 当前就是该方法对应的融合结果。

### `candidate_names`
- 类型：`string[]`
- 含义：本样本可用的候选结果名称列表。
- 解释：如果以后接入多种融合方法，这里会列出所有候选；当前通常只有一个。

### `candidate_count`
- 类型：`int`
- 含义：候选方法数量。

### `uncertainty_mode`
- 类型：`string`
- 含义：当前 `ignore_mask` 的基础风险建模方式。
- 当前值：`single_candidate_continuous_risk_map`
- 解释：说明当前不是离散规则投票，而是先构造连续风险图，再阈值化成 `ignore_mask`。

### `ignore_ratio`
- 类型：`float`
- 含义：最终 `ignore_mask` 中被忽略像素的占比。
- 解释：
  - 越高，说明该样本可直接用于监督的区域越少
  - 越低，说明该样本整体更可靠

### `ignore_ratio_before_artifact_merge`
- 类型：`float`
- 含义：在合并 `artifact_overlap_mask` 和 `structure_loss_mask` 之前，初始 `ignore_mask` 的占比。
- 解释：可用来观察视觉伪影检查对最终 `ignore_mask` 的增量贡献。

### `weight_maps_available`
- 类型：`bool`
- 含义：05 融合阶段是否成功生成并读取到权重包。
- 解释：
  - `true`：06 可以利用融合权重不确定性
  - `false`：06 只能更多依赖 `confidence_map` 和伪影分析

### `sample_id`
- 类型：`string`
- 含义：样本唯一 ID，格式通常为 `{dataset}__{subset}__{region}`。

### `dataset_name` / `subset_name` / `region_id`
- 类型：`string`
- 含义：样本所在数据集、子集和区域标识。

### `gt_dir`
- 类型：`string`
- 含义：当前 GT 输出目录。

### `source_stack_dir`
- 类型：`string`
- 含义：06 实际读取的源图栈目录。
- 解释：当前优先是 `MISR/outputs/cropped/...`，而不是原始 `ML`。

### `available_candidates`
- 类型：`string[]`
- 含义：本样本真正成功加载到的候选结果列表。

### `direct_export`
- 类型：`bool`
- 含义：是否直接把结果写入 `Dataset/.../GT`。
- 当前一般为 `true`。

### `num_images`
- 类型：`int`
- 含义：参与该样本后续计算的图像张数。

### `weight_pack_available`
- 类型：`bool`
- 含义：是否存在像素级融合权重包。
- 与 `weight_maps_available` 语义接近，保留在导出层元数据中。

## 2. `confidence_summary`

来源：`04_compute_focus_map.py` 的 `confidence_map`

### 字段
- `min`, `max`, `mean`, `std`
- `p10`, `p20`, `p50`, `p80`, `p90`

### 含义
- `confidence_map = best_focus_response - second_best_focus_response`
- 表示每个像素“第一名领先第二名多少”

### 解释
- `mean` 越高：04 的焦点决策整体越确定
- `std` 越高：样本内部确定性差异越大
- 低分位数很低：说明存在不少模糊区域或焦平面切换区域

## 3. `ignore_components`

来源：`build_pseudo_gt_and_mask()` 的基础风险图，以及后续 artifact 合并结果。

### 字段
- `confidence_risk_mean`
- `selected_weight_risk_mean`
- `entropy_risk_mean`
- `margin_risk_mean`
- `dominant_mismatch_ratio`
- `boundary_support_mean`
- `artifact_overlap_ratio`
- `structure_loss_ratio`

### 含义
- `confidence_risk_mean`
  - 基于 `1 - normalized_confidence`
  - 越高表示 04 低置信度区域越多
- `selected_weight_risk_mean`
  - 基于 `1 - selected_weight_map`
  - 越高表示融合时原始 `decision_map` 选中的图并不总是主导
- `entropy_risk_mean`
  - 基于 `weight_entropy_map`
  - 越高表示融合权重越分散、越不确定
- `margin_risk_mean`
  - 基于 `1 - weight_margin_map`
  - 越高表示权重第一名和第二名差距越小
- `dominant_mismatch_ratio`
  - `dominant_index_map != decision_map` 的比例
  - 越高说明融合后真正主导的图和原始决策偏差越大
- `boundary_support_mean`
  - decision 边界增强图的均值
  - 表示当前样本中“边界高风险区域”的整体覆盖程度
- `artifact_overlap_ratio`
  - `artifact_mask` 与 `low_conf_mask` 重叠区域的比例
- `structure_loss_ratio`
  - 结构损失显著区域的比例

## 4. `weight_uncertainty_summary`

来源：05 的融合权重图，经 06 重新整理。

### 顶层字段
- `weight_maps_available`
- `dominant_mismatch_ratio`
- `selected_weight_risk`
- `entropy_risk`
- `margin_risk`
- `boundary_support`

其中 `selected_weight_risk` / `entropy_risk` / `margin_risk` / `boundary_support` 都是相同格式的统计块：

- `mean`
- `std`
- `p10`
- `p50`
- `p90`

### 解释
- `selected_weight_risk`
  - 来自 `1 - selected_weight_map`
- `entropy_risk`
  - 来自 `weight_entropy_map`
- `margin_risk`
  - 来自 `1 - weight_margin_map`
- `boundary_support`
  - 来自 `decision_map` 边界的膨胀 + 模糊 + 归一化结果

这是 06 基础不确定性建模时直接参与加权的风险来源摘要。

## 5. `uncertainty_risk_percentile` / `uncertainty_risk_threshold`

来源：`build_pseudo_gt_and_mask()`

### 含义
- `uncertainty_risk_percentile`
  - 把连续风险图切成 `ignore_mask` 时使用的分位数阈值
- `uncertainty_risk_threshold`
  - 该样本对应的实际数值阈值

### 解释
- 当前通常是按高风险尾部分位数切
- 它不是固定常数阈值，而是随样本风险分布自适应变化

## 6. `uncertainty_risk_summary`

来源：基础连续风险图 `guided_uncertainty_risk`

### 字段
- `mean`, `std`, `p10`, `p50`, `p90`

### 含义
- 这是阈值化之前的连续风险图统计

### 解释
- `mean` 越高：样本整体更不稳定
- `p90` 很高：说明局部极高风险区域明显

## 7. `uncertainty_risk_guidance`

来源：基础风险图的构造参数

### 字段
- `boundary_guided`
- `gaussian_blur_ksize`
- `min_component_area`

### 含义
- `boundary_guided`
  - 是否使用 `decision_map` 边界引导风险放大
- `gaussian_blur_ksize`
  - 风险图平滑使用的高斯核大小
- `min_component_area`
  - `ignore_mask` 连通域筛选的最小面积

## 8. `fusion_weight_stats`

来源：05 的 `fusion_weight_stats.json`

### 字段
- `image_names`
- `num_images`
- `selected_weight_mean / p10 / p50 / p90`
- `weight_margin_mean / p10 / p50 / p90`
- `weight_entropy_mean / p10 / p50 / p90`
- `source_weight_mean`
- `dominant_index_histogram`
- `fusion_parameters`

### 关键含义
- `selected_weight_mean`
  - 原始 `decision_map` 对应那张图，在最终融合中平均拿到多少权重
- `weight_margin_mean`
  - 第一名权重和第二名权重的平均差距
- `weight_entropy_mean`
  - 权重分布平均有多分散
- `source_weight_mean`
  - 每张源图在整张图中平均贡献了多少融合权重
- `dominant_index_histogram`
  - 最终权重里，各源图作为主导图的像素数统计
- `fusion_parameters`
  - 05 的关键参数快照

### 解释建议
- `selected_weight_mean` 高、`weight_entropy_mean` 低
  - 融合更果断
- `selected_weight_mean` 低、`weight_entropy_mean` 高
  - 融合更犹豫、更偏软混合

## 9. `artifact_check`

来源：`src/qc/artifact_check.py`

### 字段
- `artifact_score`
- `boundary_artifact_score`
- `border_residue_score`
- `weight_uncertainty_score`
- `structure_loss_score`
- `structure_preservation_score`
- `lowconf_overlap_score`
- `artifact_mask_ratio`
- `overlap_mask_ratio`
- `structure_loss_mask_ratio`
- `structure_focus_ratio`

### 含义
- `artifact_score`
  - 综合伪影分数
  - 是边界伪影、边缘残留、权重不确定性、结构损失的加权结果
- `boundary_artifact_score`
  - decision 边界附近的异常梯度强度
- `border_residue_score`
  - 图像边缘是否仍残留黑边或低强度无效区
- `weight_uncertainty_score`
  - 权重图带来的平均不稳定程度
- `structure_loss_score`
  - 结构显著区域里，融合后结构响应损失的平均强度
- `structure_preservation_score`
  - 与硬参考相比，融合图保住结构的程度，越接近 1 越好
- `lowconf_overlap_score`
  - 低置信度区与伪影区重叠的比例
- `artifact_mask_ratio`
  - 综合伪影掩码面积占比
- `overlap_mask_ratio`
  - `artifact_mask ∩ low_conf_mask` 的面积占比
- `structure_loss_mask_ratio`
  - 结构损失显著区域占比
- `structure_focus_ratio`
  - 被视为“结构关键区域”的面积占比

## 10. `evaluation_metrics`

来源：`src/qc/evaluation_metrics.py`

这一块是新增的分层评估结果，分为 4 组。

### 10.1 `evaluation_settings`
- `pairwise_max_dim`
  - 成对指标计算前最长边缩放上限
- `glcm_levels`
  - 纹理统计中灰度量化级数
- `reference_mode`
  - 参考图构造方式
  - 当前值：`decision_selected_hard_reference`
- `source_count`
  - 源图数量
- `source_names`
  - 源图文件名列表

### 10.2 `fusion_information_preservation`
- `qabf`
  - 边缘信息保留质量指标，越高越好
- `mutual_information_sum`
  - 融合图和所有源图互信息之和
- `mutual_information_mean`
  - 平均互信息
- `mutual_information_per_source`
  - 每张源图与融合图的互信息
- `vif_mean`
  - 平均视觉信息保真度
- `vif_per_source`
  - 每张源图与融合图的 VIF
- `entropy`
  - 融合图熵与源图熵的对比摘要
- `spatial_frequency`
  - 融合图空间频率与源图空间频率的对比摘要

其中 `entropy` / `spatial_frequency` 的结构为：
- `fused`
- `source_mean`
- `source_max`
- `fused_minus_source_mean`
- `fused_to_source_max_ratio`

### 10.3 `sharpness`
- `laplacian_variance`
- `tenengrad`
- `local_high_frequency_energy`

这三项都采用和上面相同的摘要结构：
- `fused`
- `source_mean`
- `source_max`
- `fused_minus_source_mean`
- `fused_to_source_max_ratio`

解释方式：
- `fused_to_source_max_ratio > 1`
  - 融合图在该清晰度指标上超过最清晰源图
- 明显低于 1
  - 融合后可能偏糊或细节损失较多

### 10.4 `pathology_feature_fidelity`

#### 公共字段
- `reference_mode`
- `reference_available`

如果 `reference_available = true`，会包含以下 4 组指标：

#### `nuclear_morphology`
- `consistency_score`
  - 核形态一致性分数，越接近 1 越好
- `normalized_difference`
  - 参考图与融合图之间的平均归一化差异，越小越好
- `reference_stats`
- `fused_stats`
- `component_differences`

`reference_stats` / `fused_stats` 包括：
- `count`
- `density`
- `area_mean`
- `area_median`
- `circularity_mean`
- `aspect_ratio_mean`
- `mask_ratio`

#### `edge_consistency`
- `f1`
- `precision`
- `recall`
- `iou`
- `reference_edge_ratio`
- `fused_edge_ratio`

含义：融合图边缘与硬参考边缘的一致性。

#### `texture_statistics`
- `consistency_score`
- `normalized_difference`
- `reference_features`
- `fused_features`
- `feature_differences`

`reference_features` / `fused_features` 包括：
- `contrast`
- `homogeneity`
- `energy`
- `correlation`

含义：基于 GLCM 的纹理统计一致性。

#### `stain_consistency`
- `consistency_score`
- `mean_difference`
- `std_difference`
- `histogram_intersection`
- `channel_statistics`

`channel_statistics` 在 LAB 三个通道上记录：
- `reference_mean`
- `fused_mean`
- `reference_std`
- `fused_std`
- `histogram_intersection`

含义：融合图和参考图在亮度/染色分布上的一致性。

### 10.5 `reference_similarity`

#### 字段
- `reference_mode`
- `reference_available`
- `psnr`
- `ssim`

#### 说明
- 这里的参考图不是人工真值 GT
- 当前是根据 `decision_map` 从源图栈拼出的硬参考图
- 因此 `PSNR/SSIM` 表示“融合图相对硬参考的接近程度”，不是对真实标签的监督指标

## 11. `review`

来源：`src/qc/reviewer.py`

### 字段
- `review_status`
- `review_score`
- `reasons`
- `metrics`
- `thresholds`

### 含义
- `review_status`
  - 当前样本的规则型审核结论
  - 常见值：`pass` / `warning` / `reject`
- `review_score`
  - 规则扣分后的最终分数
- `reasons`
  - 触发 warning 或 reject 的原因列表
- `metrics`
  - 参与审核的关键指标快照
- `thresholds`
  - 本次审核使用的阈值配置

### 解释
- 这是一个规则型验收层，不直接参与 `pseudo_gt` 生成
- 主要用于后处理筛样本、排查质量问题

## 12. 使用建议

### 看 `ignore_mask` 稳不稳
优先看：
- `ignore_ratio`
- `ignore_ratio_before_artifact_merge`
- `ignore_components`
- `artifact_check.structure_loss_score`

### 看 05 融合是不是太犹豫
优先看：
- `fusion_weight_stats.selected_weight_mean`
- `fusion_weight_stats.weight_entropy_mean`
- `fusion_weight_stats.weight_margin_mean`

### 看融合图是不是保住了细节
优先看：
- `evaluation_metrics.sharpness`
- `evaluation_metrics.fusion_information_preservation.qabf`
- `evaluation_metrics.reference_similarity.ssim`

### 看病理结构有没有被抹平
优先看：
- `artifact_check.structure_preservation_score`
- `evaluation_metrics.pathology_feature_fidelity.nuclear_morphology`
- `evaluation_metrics.pathology_feature_fidelity.edge_consistency`
- `evaluation_metrics.pathology_feature_fidelity.texture_statistics`
- `evaluation_metrics.pathology_feature_fidelity.stain_consistency`

## 13. 注意事项

### `PSNR/SSIM` 的解释边界
- 当前不是对人工真值 GT
- 而是对“按 `decision_map` 从源图拼出来的硬参考图”
- 所以它更适合衡量“融合是否偏离原始最佳决策结构”，不适合当成绝对监督质量

### 核形态统计的解释边界
- 目前是基于启发式阈值和连通域做的“核样结构”近似分割
- 更适合做相对比较，不适合当成严格病理计量结果

### 指标之间的关系
- `selected_weight_mean` 高、`weight_entropy_mean` 低：融合更果断
- `ignore_ratio` 高、`artifact_score` 高：样本整体更危险
- `SSIM` 高但 `nuclear_morphology` 差：说明像素层面接近，但病理形态统计仍有偏差

