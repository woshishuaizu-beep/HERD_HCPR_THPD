# HERD-RTDETRv2 应用与训练全流程指南

## 1. 本文档说明什么

本文档说明如何把已经开发好的 HERD-RTDETRv2 应用到当前 TQVGDC 数据集或未来的新数据集。

重点包括：

- 如何指定数据集路径；
- 如何指定全部类别、目标类别和 hard confuser 类别；
- 如何告诉 pipeline 是否已有 RT-DETRv2-L 基线模型；
- 两阶段训练分别做什么；
- baseline 和 HERD-HCPR 各训练多少 epoch；
- 目标类别在训练早期如何参与；
- 如何选择最终模型 checkpoint；
- 如何进行测试和高置信曲线对比。

推荐总体流程为：

```text
编写 dataset task YAML
  -> 训练 RT-DETRv2-L baseline 或加载已有 baseline
  -> 冻结 baseline 主检测器
  -> HERD-HCPR 目标类别高置信定向优化
  -> 使用 strict target-aware 指标选择 checkpoint
  -> 得到最终测试/推理模型
```

## 2. 核心思想

HERD-RTDETRv2 不是从头替代 RT-DETRv2-L，也不是继续 full fine-tune 整个检测器。推荐路线是 baseline-preserving：

1. 先训练或提供一个强 RT-DETRv2-L baseline；
2. 冻结 baseline 主检测器；
3. 只训练小规模目标感知校准模块：
   - `decoder.dec_logit_adapter`
   - `decoder.dec_role_head`
4. 使用目标类别高置信可靠性指标选 checkpoint，同时防止 AP 和 recall 相对基线下降。

对于建成遗产检测，这意味着模型会学习：

- 哪些类别是用户真正关心的目标遗产；
- 哪些类别是容易混淆的 hard confuser；
- 如何把已经检测正确的目标遗产框推到更高置信区间；
- 如何抑制 hard confuser 被误判为高分 target。

## 3. 主要文件

一键任务配置模板：

```text
rtdetrv2_pytorch/configs/herd/pipeline_task_tqvgdc_example.yml
```

一键训练脚本：

```text
rtdetrv2_pytorch/tools/run_herd_pipeline.ps1
```

自动生成的训练配置目录：

```text
rtdetrv2_pytorch/configs/herd/generated/
```

当前 TQVGDC 最终 strict 结果目录：

```text
PLEASE_SET_LOCAL_PATH
HERD_DETECTION_PERFORMANCE_HIGH_CONF_STABLE_CONFGUARD_RESUME_LONG_STRICT
```

## 4. 数据集 task YAML 怎么写

如果换到一个新数据集，建议创建一个类似下面的 task YAML：

```yaml
dataset_name: my_heritage_dataset

train_images: PLEASE_SET_LOCAL_PATH
val_images: PLEASE_SET_LOCAL_PATH
train_ann: PLEASE_SET_LOCAL_PATH
val_ann: PLEASE_SET_LOCAL_PATH

class_names: [class_a, class_b, class_c, class_d]
target_class_names: [class_a, class_c]
hard_confuser_names: [class_b, class_d]
other_class_names: []

output_root: PLEASE_SET_LOCAL_PATH
pretrained_checkpoint: PLEASE_SET_LOCAL_PATH

imgsz: 960
batch_size: 4
num_workers: 4
seed: 42

baseline:
  epochs: 200
  train_scales: [896, 928, 960, 992, 1024]
  early_stop_enabled: true
  early_stop_metric: target_AP50-95
  early_stop_patience: 18
  early_stop_min_epoch: 60
  existing_checkpoint: ""
  existing_performance_dir: ""

hcpr:
  epochs: 16
  best_metric: guarded_high_conf_strict_score
  early_stop_enabled: true
  early_stop_metric: guarded_high_conf_strict_score
  early_stop_patience: 6
  early_stop_min_epoch: 9
```

当前 TQVGDC 的类别配置为：

```yaml
class_names: [NSV, SB, NCV, NBV, WB, MG, WV, TG]
target_class_names: [NSV, NCV]
hard_confuser_names: [NBV, MG, TG, WV, SB, WB]
other_class_names: []
```

这里最重要的是 `target_class_names` 和 `hard_confuser_names`。HERD 的定向优化就是围绕这两组类别展开。

## 5. 如何告诉模型是否已有 RT-DETRv2-L 基线

### 5.1 情况 A：还没有 baseline

如果这个数据集还没有训练过 RT-DETRv2-L baseline，就保持下面两个字段为空：

```yaml
baseline:
  existing_checkpoint: ""
  existing_performance_dir: ""
```

然后运行：

```powershell
cd PLEASE_SET_LOCAL_PATH

powershell -ExecutionPolicy Bypass -File ./tools/run_herd_pipeline.ps1 `
  -TaskConfig ./configs/herd/pipeline_task_tqvgdc_example.yml `
  -Device cuda
```

pipeline 会自动完成：

1. 统计数据集尺度先验；
2. 生成 baseline 训练配置；
3. 训练 RT-DETRv2-L baseline；
4. 写出 baseline 指标；
5. 加载 baseline best checkpoint；
6. 生成 HERD-HCPR 配置；
7. 训练 HERD-HCPR；
8. 写出最终 HERD-HCPR 结果目录。

### 5.2 情况 B：已经有 baseline

如果已经有 RT-DETRv2-L baseline，填写：

```yaml
baseline:
  existing_checkpoint: PLEASE_SET_LOCAL_PATH
  existing_performance_dir: PLEASE_SET_LOCAL_PATH
```

其中 `existing_performance_dir` 至少需要包含：

```text
performance_summary.json
per_class_metrics.csv
```

然后运行同一个命令：

```powershell
powershell -ExecutionPolicy Bypass -File ./tools/run_herd_pipeline.ps1 `
  -TaskConfig ./configs/herd/pipeline_task_tqvgdc_example.yml `
  -Device cuda
```

pipeline 会自动跳过 baseline 训练，直接进入 HERD-HCPR 定向优化。

也可以显式指定跳过 baseline：

```powershell
powershell -ExecutionPolicy Bypass -File ./tools/run_herd_pipeline.ps1 `
  -TaskConfig ./configs/herd/pipeline_task_tqvgdc_example.yml `
  -Device cuda `
  -SkipBaseline
```

只有当 baseline checkpoint 和 baseline 指标目录都已经存在时，才建议使用 `-SkipBaseline`。

## 6. 两阶段 epoch 怎么设置

### 6.1 RT-DETRv2-L baseline 阶段

baseline 阶段是完整检测器训练。推荐默认值：

```yaml
baseline:
  epochs: 200
  early_stop_min_epoch: 60
  early_stop_patience: 18
  early_stop_metric: target_AP50-95
```

如果数据集较小，可以考虑：

```yaml
baseline:
  epochs: 100-150
  early_stop_min_epoch: 40-50
```

如果数据集较大或类别较复杂，可以考虑：

```yaml
baseline:
  epochs: 200-250
  early_stop_min_epoch: 60-80
```

baseline 阶段要训练到目标类别指标相对稳定。最重要的 baseline 指标是：

- `target_AP50-95`
- `target_Recall50_AR100`
- `target_Recall50-95_AR100`

baseline checkpoint 建议用 `target_AP50-95` 选择，而不是只看 overall mAP。

### 6.2 HERD-HCPR 阶段

HERD-HCPR 阶段不是完整检测器训练，只训练小规模 adapter 和 role head。

推荐默认值：

```yaml
hcpr:
  epochs: 16
  early_stop_min_epoch: 9
  early_stop_patience: 6
  best_metric: guarded_high_conf_strict_score
```

推荐范围：

```text
12-16 epoch
```

不建议默认训练太久。TQVGDC 当前经验是：

- epoch 9：保守、AP 稳定；
- epoch 19：高置信 recall 和 confuser 更优；
- epoch 20 以后：高置信 recall 仍可能保持强，但 `target_AP50-95` 会出现轻微负波动。

因此实际策略应是：

```text
正式训练：12-16 epoch
稳定性验证：可额外 resume 到 24-28 epoch
最终选点：使用 guarded_high_conf_strict_score，不使用 last epoch
```

## 7. 目标类别在训练初期怎么用

目标类别不是只在最后评估时使用，而是从 pipeline 开始就参与。

### 7.1 baseline 阶段

baseline 阶段仍然训练标准 RT-DETRv2-L 检测器，不直接改变 loss 来偏置目标类别。这是有意设计的：baseline 需要先学到稳健的通用定位能力。

但是 `target_class_names` 会用于：

- 每个 epoch 的 target 指标统计；
- baseline checkpoint 选择；
- 后续 HERD-HCPR 的 baseline 对照；
- 生成 target vs baseline 的性能报告。

baseline 阶段的目标类别使用逻辑可以概括为：

```text
target_class_names -> target metrics -> target_AP50-95 checkpoint selection
```

### 7.2 HERD-HCPR 阶段

HERD-HCPR 阶段会直接把目标类别用于训练目标。

配置生成时，每个类别会被映射为：

```text
target
hard_confuser
other
background
```

从 HERD-HCPR 第一个 epoch 开始：

- target GT 匹配会被识别；
- hard-confuser GT 匹配会被识别；
- 可靠 target 预测会被鼓励进入更高置信区间；
- hard-confuser 预测会被抑制，不让它们获得高 target score；
- role head 学习 query 属于 target、hard confuser 还是 background；
- baseline-anchor loss 限制 adapter 不能偏离 RT-DETRv2-L 太远。

HERD-HCPR 中还有 warmup：

```yaml
high_conf_warmup_epochs: 5
```

这表示目标类别高置信优化从一开始就存在，但影响力逐步增加，避免一上来过猛导致后续训练回落。

## 8. HERD-HCPR 实际训练哪些参数

HERD-HCPR 会冻结主检测器：

```yaml
herd:
  freeze_detector: true
  trainable_param_patterns:
    - ^decoder/.dec_logit_adapter
    - ^decoder/.dec_role_head
```

被冻结的部分包括：

- backbone；
- encoder；
- decoder 主特征路径；
- bbox 回归头；
- 大部分分类检测结构。

被训练的部分是：

- logit adapter；
- role head。

这样做的目的，是保护 baseline 的定位能力，只学习目标类别高置信可靠性和 target/confuser 解耦。

## 9. 最终 checkpoint 如何选择

最终 checkpoint 应使用：

```yaml
best_metric: guarded_high_conf_strict_score
```

该指标奖励：

- `score >= 0.50/0.60/0.70/0.80/0.90` 的高置信 target recall；
- `target_AP50` 持平或提升；
- `target_AP50-95` 持平或提升；
- `target_Recall50_AR100` 持平或提升；
- `target_Recall50-95_AR100` 持平或提升；
- `confuser_as_target_rate` 降低。

该指标惩罚：

- AP50-95 掉到 baseline 以下；
- recall 掉到 baseline 以下；
- 仅靠抬分制造的高置信提升；
- hard confuser 被推成高分 target。

因此不要自动选择最后一个 epoch。

## 10. 可选：直接生成高置信曲线对比

如果希望自动输出 baseline 与 HERD-HCPR 的高置信对比曲线，可以运行：

```powershell
powershell -ExecutionPolicy Bypass -File ./tools/run_herd_pipeline.ps1 `
  -TaskConfig ./configs/herd/pipeline_task_tqvgdc_example.yml `
  -Device cuda `
  -RunDirectCompare
```

主要输出包括：

```text
high_confidence_vs_rtdetrv2l.csv
high_confidence_vs_rtdetrv2l_summary.json
```

这些文件可以直接用于论文表格或补充材料。

## 11. 当前 TQVGDC 参考结果

当前 strict 选择的 HERD-HCPR checkpoint 为：

```text
PLEASE_SET_LOCAL_PATH
HERD_DETECTION_PERFORMANCE_HIGH_CONF_STABLE_CONFGUARD_RESUME_LONG_STRICT/best.pth
```

相较 RT-DETRv2-L 基线：

| 指标 | 基线 | HERD-HCPR strict | 变化 |
|---|---:|---:|---:|
| `target_AP50` | 0.802763 | 0.803037 | +0.000274 |
| `target_AP50-95` | 0.627896 | 0.628022 | +0.000125 |
| `target_Recall50_AR100` | 0.995441 | 0.995441 | +0.000000 |
| `target_Recall50-95_AR100` | 0.856855 | 0.857673 | +0.000818 |
| high-conf R@0.5, score >= 0.70 | 0.756637 | 0.811947 | +0.055310 |
| high-conf R@0.5, score >= 0.80 | 0.686947 | 0.769912 | +0.082965 |
| high-conf R@0.5, score >= 0.90 | 0.434735 | 0.688053 | +0.253319 |
| `confuser_as_target_rate` | 0.216656 | 0.188462 | -0.028193 |

解释：

- 普通 R50 保持不下降；
- R50-95 有小幅提升；
- 高置信 target recall 显著提升；
- hard confuser 误判为 target 的比例降低。

## 12. 测试与推理

测试或推理时，应同时使用 HERD-HCPR checkpoint 和对应 config。

当前 TQVGDC strict checkpoint：

```text
checkpoint:
PLEASE_SET_LOCAL_PATH
HERD_DETECTION_PERFORMANCE_HIGH_CONF_STABLE_CONFGUARD_RESUME_LONG_STRICT/best.pth

config:
rtdetrv2_pytorch/configs/herd/herd_rtdetrv2_l_tqvgdc_high_conf_stable_confguard_resume_long.yml
```

不要把 HERD-HCPR checkpoint 直接配普通 RT-DETR config 使用。原因是 HERD checkpoint 包含 logit adapter 和 role head，普通 RT-DETR config 不包含这些结构。

## 13. 未来数据集的推荐实践

应用到未来数据集时，建议遵循：

1. 训练前先写清楚 `class_names`。
2. 训练前必须指定 `target_class_names`。
3. 如果有视觉相似的非目标类别，应指定 `hard_confuser_names`。
4. 先训练或提供强 RT-DETRv2-L baseline。
5. baseline checkpoint 用 `target_AP50-95` 选择。
6. HERD-HCPR 训练 12-16 epoch。
7. HERD-HCPR checkpoint 用 `guarded_high_conf_strict_score` 选择。
8. 报告标准 target 指标和高置信 recall 指标。
9. 如果要写论文，最好在独立 test split 或第二数据集上复验。

最终可以这样概括方法：

> 在强 RT-DETRv2-L 基线基础上，HERD-HCPR 通过基线锚定的目标感知校准，在保持普通目标召回和定位质量的同时，提高用户指定建成遗产类别在高置信区间的检测可靠性，并降低 hard confuser 到 target 的误判。
