# HERD-HCPR 方法说明：基线锚定的高置信目标可靠性优化

## 1. 方法目标

HERD-RTDETRv2 面向遥感影像中的建成遗产目标检测，尤其关注边界非刚性、空间包络模糊、容易与相似类别混淆的目标。它不是追求所有类别平均提升，而是让用户在训练前明确指定：

- 数据集路径；
- 全部类别名称；
- 需要重点保护和检出的目标遗产类别；
- 容易与目标类别混淆的 hard confuser 类别。

在 TQVGDC 上，目标类别为 `NSV` 和 `NCV`，hard confuser 为 `NBV`、`MG`、`TG`、`WV`、`SB`、`WB`。

HERD-HCPR 的核心问题是：

> 当 RT-DETRv2-L 的普通 R50 已经接近天花板时，能否在不破坏定位质量的前提下，让目标遗产类别在更高置信度区间仍然保持更高召回，同时降低与 hard confuser 的混淆？

这里的 HCPR 指 **High-Confidence Priority Reliability**，即高置信目标优先可靠性。

## 2. 研究动机

RT-DETRv2-L 基线在 TQVGDC 目标类别上的普通 R50 已经非常高：

| 指标 | RT-DETRv2-L 基线 |
|---|---:|
| `target_Recall50_AR100` | 0.995441 |
| `target_Recall50-95_AR100` | 0.856855 |
| `target_AP50-95` | 0.627896 |

这说明：如果继续强行提高普通 R50，空间已经很小，而且很容易伤害 AP50-95。

但是从实际遗产监测流程看，高置信区间更重要。人工核查、自动筛查、预警系统通常会优先看 `score >= 0.70`、`0.80`、`0.90` 的结果。如果一个目标虽然被检测到了，但分数不够高，它在实际工作流里仍可能被忽略。

因此 HERD-HCPR 的目标不是“让所有目标分数都变大”，而是：

```text
让已经定位正确、类别正确的目标遗产检测框进入更高置信区间；
同时避免 hard confuser 被误推成目标类别的高分检测。
```

## 3. 两阶段训练框架

HERD-HCPR 推荐使用两阶段训练。

### 3.1 第一阶段：训练 RT-DETRv2-L 基线

第一阶段训练标准 RT-DETRv2-L 检测器，包括：

- backbone；
- encoder；
- decoder；
- 分类头；
- bbox 回归头。

这一阶段的目标是获得一个强定位能力、强泛化能力的基线检测器。

当前 TQVGDC 实验使用的 RT-DETRv2-L 基线路径为：

```text
PLEASE_SET_LOCAL_PATH
```

### 3.2 第二阶段：HERD-HCPR 定向优化

第二阶段加载 RT-DETRv2-L 基线，并冻结主检测器，只训练小规模目标感知校准模块：

- `decoder.dec_logit_adapter`
- `decoder.dec_role_head`

主 detector 不再大幅改变，因此 RT-DETRv2-L 已经学到的定位能力被保留下来。HERD-HCPR 学的是目标类别高置信校准和 target/confuser 解耦，而不是重新训练整个检测器。

在 TQVGDC 上，HERD-HCPR 的可训练参数量约为：

```text
trainable parameters: 413,496
frozen detector parameters: 42,743,412
```

这点很重要：HERD-HCPR 不是在重新拟合数据集，而是在强基线周围做一个受约束的、目标类别感知的分数可靠性校准。

## 4. 方法组成

### 4.1 类别角色建模

HERD 通过 YAML 配置把每个类别分配到一个角色：

- `target`
- `hard_confuser`
- `other`
- `background`

因此方法不是写死 `NSV` 或 `NCV`。如果换到其他数据集，只需要改：

```yaml
herd:
  class_names: [...]
  target_class_names: [...]
  hard_confuser_names: [...]
```

例如 THPD 可以把 `normal`、`modified`、`new`、`destroyed`、`dilapidated` 设为 target，把 `others_t`、`others_m`、`heritage_site` 设为 hard confuser。

### 4.2 可靠目标提升

HERD-HCPR 不会无差别提高所有 target 类预测分数。只有满足以下条件的预测才会被鼓励进入高置信区间：

- 与目标类别 GT 匹配；
- IoU 达到质量阈值；
- 预测框中心与 GT 中心足够接近；
- 类别属于用户指定的 target classes。

也就是说，HERD-HCPR 只提升“已经检测正确但分数还不够高”的目标框。

这解释了为什么高置信 recall 会提高，同时 AP50-95 没有被大幅破坏。

### 4.3 hard confuser 抑制

对于 hard confuser 类别，HERD-HCPR 施加相反约束：它不希望这些目标拿到高 target score。

这对建成遗产检测非常关键，因为很多非目标建筑形态或遗产相似结构，在卫星图中会与目标遗产空间包络非常接近。

HERD-HCPR 的目标不是：

```text
把 NSV/NCV 的所有分数都抬高。
```

而是：

```text
把定位正确的 NSV/NCV 变得更可靠；
把 NBV/MG/TG/WV/SB/WB 等 hard confuser 与 target 高分解耦。
```

### 4.4 基线锚定信任域

HERD-HCPR 使用 HERD-BATR，即 baseline-anchored trust region。

它把冻结的 RT-DETRv2-L logits 当作参考，让 adapter 只学习小幅度校正：

```text
adapted logits = baseline logits + small target-aware correction
```

如果校正幅度过大，就会被 `loss_baseline_anchor` 惩罚。

这个机制避免三类失败：

1. target score 被过度抬高；
2. hard confuser 被误推成 target；
3. 分数排序脱离定位质量，导致 AP50-95 下降。

因此 HERD-HCPR 可以提高高置信区间 performance，同时不会像 full fine-tune 那样快速破坏 RT-DETRv2-L 已经学好的定位能力。

### 4.5 严格 checkpoint 选择

HERD-HCPR 不按最后一个 epoch 选模型，也不只按 high-conf recall 选模型。

当前推荐指标为：

```text
guarded_high_conf_strict_score
```

它奖励：

- `score >= 0.50/0.60/0.70/0.80/0.90` 的目标类别高置信召回；
- `target_AP50` 持平或提升；
- `target_AP50-95` 持平或提升；
- `target_Recall50_AR100` 持平或提升；
- `target_Recall50-95_AR100` 持平或提升；
- hard confuser 误判为 target 的比例下降。

它惩罚：

- target AP50-95 掉到基线以下；
- target recall 掉到基线以下；
- 只靠粗暴抬分获得的高置信提升；
- hard confuser 获得高分 target 预测。

这让模型选择更符合“真实检测性能提升”，而不是只让分数表看起来更好。

## 5. 损失函数

HERD-HCPR 的总损失可以概括为：

```text
L = lambda_vfl * L_vfl
  + lambda_role * L_role
  + lambda_hc * L_high_conf_priority
  + lambda_anchor * L_baseline_anchor
  + lambda_margin * L_priority_margin
```

各部分含义如下：

- `L_vfl`：保留 RT-DETRv2 的分类监督形式，避免校准模块偏离检测任务。
- `L_role`：训练 role head 区分 target、hard confuser、other、background。
- `L_high_conf_priority`：把可靠 target 检测推向高置信区间，并抑制 hard confuser 的 target 高分。
- `L_baseline_anchor`：限制 adapter 偏离冻结基线 logits 的程度。
- `L_priority_margin`：增强 target 与 hard confuser 的分数间隔。

由于 bbox 回归路径冻结，该目标主要改变“分数可靠性”和“target-confuser 解耦”，而不是重新学习框的位置。

## 6. 评估指标

HERD-HCPR 保留标准 target 指标：

- `target_AP50`
- `target_AP50-95`
- `target_Recall50_AR100`
- `target_Recall50-95_AR100`

同时增加高置信 recall：

```text
target_high_conf_recall_iou50_score70
target_high_conf_recall_iou50_score80
target_high_conf_recall_iou50_score90
```

这些不是普通分数统计，而是经过 GT 匹配后的 recall：

```text
R(score >= s, IoU >= 0.50)
  = 被同类别预测框以 IoU >= 0.50 且 score >= s 检出的 target GT 数量
    / target GT 总数量
```

因此，提高这些指标意味着：更多真实目标实例被高置信检测到。

混淆指标为：

```text
confuser_as_target_rate
```

该指标越低，说明 hard confuser 越不容易被误判成 target。

## 7. TQVGDC 当前结果与 150 epoch 长训验证

最新完整长训实验从同一个 RT-DETRv2-L baseline `best.pth` 重新开始 HERD-HCPR 定向优化，训练 epoch 0-149，共 150 个验证点。结果目录为：

```text
PLEASE_SET_LOCAL_PATH
HERD_HCPR_TQVGDC_FROM_RTDETRV2L_E150
```

最终 best 出现在 `epoch = 111`，选择依据是 `guarded_high_conf_strict_score`。部署时推荐使用该目录下的 `best.pth`；`last.pth` 也保持正向，但 strict 综合指标略低。

### 7.1 E150 best epoch111 标准 target 指标

| 指标 | RT-DETRv2-L 基线 | HERD-HCPR E150 best epoch111 | 变化 |
|---|---:|---:|---:|
| `target_AP50` | 0.802763 | 0.804239 | +0.001475 |
| `target_AP50-95` | 0.627896 | 0.628600 | +0.000704 |
| `target_Recall50_AR100` | 0.995441 | 0.995441 | +0.000000 |
| `target_Recall50-95_AR100` | 0.856855 | 0.857673 | +0.000818 |

普通 R50 全程守住，R50-95 和 AP50-95 都保持小幅正增益，说明长训没有破坏 RT-DETRv2-L 原有定位能力。

### 7.2 E150 best epoch111 高置信 target recall

| 指标 | RT-DETRv2-L 基线 | HERD-HCPR E150 best epoch111 | 绝对提升 | 相对提升 |
|---|---:|---:|---:|---:|
| high-conf R@0.5, score >= 0.70 | 0.756637 | 0.815265 | +0.058628 | +7.75% |
| high-conf R@0.5, score >= 0.80 | 0.686947 | 0.779867 | +0.092920 | +13.53% |
| high-conf R@0.5, score >= 0.90 | 0.434735 | 0.699115 | +0.264381 | +60.81% |

最显著的提升仍然出现在最高置信区间。基线模型在 `score >= 0.90` 时会丢掉大量本来检测正确的目标，而 HERD-HCPR 将这部分目标稳定推入高置信结果集。

### 7.3 E150 best epoch111 confuser 降低

| 指标 | RT-DETRv2-L 基线 | HERD-HCPR E150 best epoch111 | 变化 |
|---|---:|---:|---:|
| `confuser_as_target_rate` | 0.216656 | 0.195402 | -0.021254 |
| `guarded_high_conf_strict_score` | 0.684430 | 0.787203 | +0.102774 |

这说明 HERD-HCPR 的高置信提升不是靠把所有 target 分数粗暴抬高得到的；在高置信 target recall 明显提升的同时，hard confuser 被误判为 target 的比例仍低于基线。

### 7.4 E150 last epoch149 稳定性

最后一轮 `epoch = 149` 也没有崩，关键指标相对基线仍然为正：

| 指标 | epoch149 变化 |
|---|---:|
| `target_AP50` | +0.001546 |
| `target_AP50-95` | +0.000756 |
| `target_Recall50_AR100` | +0.000000 |
| `target_Recall50-95_AR100` | +0.000818 |
| high-conf R@0.5, score >= 0.70 | +0.057522 |
| high-conf R@0.5, score >= 0.80 | +0.090708 |
| high-conf R@0.5, score >= 0.90 | +0.262168 |
| `confuser_as_target_rate` | -0.019519 |
| `guarded_high_conf_strict_score` | +0.101254 |

这次 150 epoch 结果证明：HERD-HCPR 没有出现“早期好看、后期掉回 baseline”的问题。R50 长期守住，高置信区间长期稳定高于 baseline，后半程还能继续刷新 best。

## 8. 推荐训练长度与模型选择

HERD-HCPR 的关键不是固定选择最后一个 epoch，而是始终按 `guarded_high_conf_strict_score` 选择 checkpoint。

当前推荐可以分成两种场景：

```text
快速复现实验:
  max epoch: 24
  best_metric: guarded_high_conf_strict_score

论文级稳定性实验:
  max epoch: 150
  best_metric: guarded_high_conf_strict_score
  report: best checkpoint + last checkpoint stability
```

早期 16-24 epoch 设置适合快速验证方法是否有效；150 epoch 长训更适合证明训练轨迹稳定性。TQVGDC 当前经验是：

- 短训阶段已经能看到高置信 recall 和 confuser 降低；
- E150 best epoch111 给出当前最强 strict 综合结果；
- E150 last epoch149 仍保持正向，说明 baseline anchor 和 strict selection 能抑制后期漂移；
- 最终部署应使用 `best.pth`，不要因为 `last.pth` 也不错就默认选择最后一轮。

## 9. 核心模块 Ablation 结果

HERD-HCPR 的核心模块 ablation 结果位于：

```text
PLEASE_SET_LOCAL_PATH
Ablation_res
```

所有 ablation 都从同一个 RT-DETRv2-L baseline checkpoint 出发，训练 24 epoch，不早停，并按照 `guarded_high_conf_strict_score` 选择 best checkpoint。

### 9.1 Ablation 总表

| Variant | best epoch | AP50-95 Δ | R50 Δ | R50-95 Δ | score80 Δ | score90 Δ | confuser rate Δ | strict score Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `role_only_no_adapter_e24` | 7 | -0.000003 | +0.000000 | -0.000144 | +0.042035 | +0.196903 | -0.005856 | +0.044084 |
| `no_high_conf_priority_e24` | 11 | +0.000464 | +0.000000 | +0.000818 | +0.058628 | +0.238938 | -0.034483 | +0.071654 |
| `no_baseline_anchor_e24` | 4 | +0.001398 | +0.002404 | +0.001661 | +0.077434 | +0.266593 | -0.020820 | +0.095891 |
| `no_role_fusion_e24` | 19 | +0.000759 | +0.000000 | +0.000818 | +0.040929 | +0.070796 | -0.022555 | +0.049111 |
| `no_confuser_guard_e24` | 18 | +0.000643 | +0.000000 | +0.003288 | +0.076327 | +0.254425 | -0.011494 | +0.095167 |
| `full_hcpr_e24` | 23 | +0.000282 | +0.000000 | +0.000818 | +0.084071 | +0.255531 | -0.027326 | +0.096263 |

### 9.2 模块作用结论

- `dec_logit_adapter` 是必要模块。`role_only_no_adapter_e24` 的 score80 delta 只有 `+0.042035`，明显弱于 Full HCPR 的 `+0.084071`，说明只靠 role 后处理不足以系统性提高高置信 recall。
- `L_high_conf_priority` 是高置信收益的主要来源。去掉该损失后，score80 和 strict score 都明显低于完整方法。
- `baseline_anchor` 的主要价值是稳定性，而不是单纯拉高峰值。`no_baseline_anchor_e24` 的 best strict delta 为 `+0.095891`，但 last strict delta 只有 `+0.032008`；Full HCPR 的 best 和 last strict delta 都为 `+0.096263`，说明蒸馏式锚定能防止训练后期漂移。
- `role head / role-score fusion` 对最高置信段非常关键。去掉后 score90 delta 只有 `+0.070796`，而 Full HCPR 为 `+0.255531`。
- `confuser guard` 对降低混淆是必要的。去掉后 `confuser_as_target_rate` 只下降 `-0.011494`，Full HCPR 可下降 `-0.027326`。
- `guarded_high_conf_strict_score` 是模型选择的一部分贡献，它避免选择“高置信数字好看但 AP/R 被伤”的 checkpoint。

这组 ablation 表明：Full HCPR 的提升不是单一技巧造成的。adapter 负责执行 target-aware logit 校准，high-conf priority 负责高置信目标召回，role 模块负责 query-level 目标/混淆分离，confuser guard 负责压制 hard confuser，baseline anchor 负责把这些校准限制在强基线的可靠边界内。

## 10. 为什么这不是单纯让数字好看

HERD-HCPR 不是简单的 score inflation。

第一，高置信 recall 必须经过 GT 匹配。只有预测框与 target GT 达到 IoU >= 0.50 且类别正确，才会计入高置信 recall。随机抬高分数不能让错误框变成正确检测。

第二，`confuser_as_target_rate` 同时下降。如果只是粗暴提高 target 分数，hard confuser 往往也会被推成 target，高混淆率会升高，而不是降低。

第三，主检测器和 bbox 回归路径被冻结。HERD-HCPR 没有通过改变框位置、放宽定位或扩大边界来制造 recall，而是在保留定位能力的基础上改进分数可靠性。

第四，`target_AP50-95` 和 `target_Recall50-95_AR100` 被严格监控。任何高置信 recall 提升但 AP/Recall 下降的 checkpoint 都会在 strict score 中被惩罚。

因此，当前结果可以支持如下判断：

> HERD-HCPR 让训练后的模型相较 RT-DETRv2-L 基线，对用户指定的目标建成遗产类别具有更高的高置信检测可靠性，同时降低与 hard confuser 的混淆，并基本保持原有定位能力。

如果用于论文最终结论，仍建议在独立 test split 或第二数据集上复验泛化。

## 11. 实际含义

在卫星图建成遗产监测中，HERD-HCPR 的实际意义是：

- 普通 R50 基本不变，说明目标没有被更多漏掉；
- 更高比例的正确 `NSV` / `NCV` 检测能进入 `score >= 0.70/0.80/0.90`；
- hard confuser 更不容易被误判成 target；
- 面向人工核查、优先巡查、遗产风险筛查时，高置信结果更可靠。

150 epoch 长训进一步说明，该收益不是短期波动；核心模块 ablation 进一步说明，该收益来自 HERD-HCPR 的目标感知校准、hard confuser 抑制和 baseline-anchored trust region 的组合，而不是单纯微调或分数膨胀。

这与 HERD 的研究目标一致：面向用户指定目标类别的、基线保持的、低混淆高置信可靠检测。
