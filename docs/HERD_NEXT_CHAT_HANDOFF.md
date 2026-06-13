# HERD-RTDETRv2 下一轮 Codex 交接文档

> 目的：把本文件复制或保留给新开的 Codex 聊天窗口读取，即可继续接手 HERD-RTDETRv2 的开发、训练、评估和论文整理工作。
>
> 当前最新结论：HERD-RTDETRv2 已从“full fine-tune 失败路线”转向稳定的 **HERD-HCPR：High-Confidence Priority Reliability**。它基于强 RT-DETRv2-L baseline，冻结主检测器，只训练小规模 target-aware logit adapter 和 role head，使用户指定目标类别在高置信区间的 recall 明显提升，同时降低 hard confuser 误判为 target 的比例，并基本守住 baseline 的 R50、R50-95 和 AP50-95。

---

## 1. 当前工作目录与环境

当前仓库根目录：

```text
PLEASE_SET_LOCAL_PATH
```

PyTorch 代码目录：

```text
PLEASE_SET_LOCAL_PATH
```

可用 Python 环境：

```text
PLEASE_SET_LOCAL_PATH
```

注意：

- 默认 `python.exe` 是 Windows Store 占位，不要用。
- 当前机器已验证 `torch 2.7.0+cu128`、`torchvision 0.22.0+cu128`、CUDA、`yaml`、`scipy`、`tensorboard`、`faster_coco_eval`、`pycocotools` 可用。
- 当前根目录不是 git repository，`git status` 会报 `fatal: not a git repository`。
- 新 Codex 如果要跑命令，优先进入 `rtdetrv2_pytorch` 目录。

---

## 2. 项目研究目标

仓库名称含义：

```text
HERD-RTDETRv2 = Heritage Envelope-aware Recall and Disentanglement RT-DETRv2
```

研究任务：

基于 RT-DETRv2-L，为遥感影像中的建成遗产目标检测开发一个 **目标类别可配置、面向非刚性边界遗产空间包络、低混淆、高置信可靠** 的检测框架。

核心不是简单提升所有类别 mAP，而是：

- 用户先指定 `target_class_names`；
- 用户先指定 `hard_confuser_names`；
- HERD 围绕这些目标类别定向优化；
- 保持类别配置化，不把 `NSV`、`NCV` 等写死在代码里；
- 优先提高目标类别高置信 recall；
- 降低 hard confuser 被误判成 target 的比例；
- 保持 RT-DETRv2-L 已有定位能力，不破坏 AP50-95。

当前方法主线：

```text
RT-DETRv2-L baseline
  -> 冻结主检测器
  -> 训练 dec_logit_adapter + dec_role_head
  -> 高置信 target recall 优化
  -> hard-confuser target-score suppression
  -> baseline-anchored trust region
  -> guarded_high_conf_strict_score 选点
```

---

## 3. 当前数据集：TQVGDC

本轮正式开发和实验只要求 TQVGDC。

数据集路径：

```text
PLEASE_SET_LOCAL_PATH
```

COCO 实际使用路径：

```text
train images:
PLEASE_SET_LOCAL_PATH

val images:
PLEASE_SET_LOCAL_PATH

train ann:
PLEASE_SET_LOCAL_PATH

val ann:
PLEASE_SET_LOCAL_PATH
```

类别顺序：

```text
[NSV, SB, NCV, NBV, WB, MG, WV, TG]
```

目标类别：

```text
NSV, NCV
```

Hard confuser：

```text
NBV, MG, TG, WV, SB, WB
```

TQVGDC 推荐 HERD 配置：

```yaml
herd:
  enabled: True
  class_names: [NSV, SB, NCV, NBV, WB, MG, WV, TG]
  target_class_names: [NSV, NCV]
  hard_confuser_names: [NBV, MG, TG, WV, SB, WB]
  other_class_names: []
```

TQVGDC 的优化方向：

- NSV/NCV 高置信检测更可靠；
- hard confuser 不要被推成 NSV/NCV 高分预测；
- R50 尽量保持 baseline 水平；
- R50-95 和 AP50-95 不能明显下降；
- 高置信区间 `score >= 0.70/0.80/0.90` 的 target recall 是当前亮点。

---

## 4. 可迁移数据集：THPD

THPD 尚未正式大规模训练，只作为未来迁移验证或 smoke test。

数据集路径：

```text
PLEASE_SET_LOCAL_PATH
```

目标类别：

```text
normal, modified, new, destroyed, dilapidated
```

推荐 HERD 配置：

```yaml
herd:
  enabled: True
  class_names: [normal, modified, others_t, others_m, new, destroyed, dilapidated, heritage_site]
  target_class_names: [normal, modified, new, destroyed, dilapidated]
  hard_confuser_names: [others_t, others_m, heritage_site]
  other_class_names: []
```

迁移时仍使用同样 pipeline：

1. 先训练或提供 RT-DETRv2-L baseline；
2. 冻结 baseline；
3. HERD-HCPR 定向优化 target 类别；
4. 用 `guarded_high_conf_strict_score` 选点。

---

## 5. RT-DETRv2-L 基线性能

官方/历史 RT-DETRv2-L baseline 目录：

```text
PLEASE_SET_LOCAL_PATH
```

关键文件：

```text
performance_summary.json
per_class_metrics.csv
best.pth
```

Baseline overall：

```text
best epoch: 70
mAP50-95:   0.5074614149508072
mAP50:      0.7135388843565196
Recall_AR100: 0.7613957741653892
FPS: 21.598
```

Baseline target 类别分项：

```text
NSV:
  AP50:              0.8311669004321631
  AP50-95:           0.6465162079442485
  Recall50_AR100:    0.9956896551724138
  Recall50-95_AR100: 0.872844827586207

NCV:
  AP50:              0.7743599987972862
  AP50-95:           0.609276310502532
  Recall50_AR100:    0.9951923076923077
  Recall50-95_AR100: 0.8408653846153846
```

Baseline target 均值：

```text
target_AP50:              0.8027634496147247
target_AP50-95:           0.6278962592233902
target_Recall50_AR100:    0.9954409814323608
target_Recall50-95_AR100: 0.8568551061007958
```

Direct high-confidence baseline 曲线位于：

```text
PLEASE_SET_LOCAL_PATH
```

Baseline high-conf R@0.5：

```text
score >= 0.70: 0.7566371681415929
score >= 0.80: 0.6869469026548672
score >= 0.90: 0.43473451327433627
```

---

## 6. 重要经验：失败路线

不要继续把 full fine-tune 作为主路线。

失败配置：

```text
rtdetrv2_pytorch/configs/herd/herd_rtdetrv2_l_tqvgdc.yml
```

它从 baseline `best.pth` 开始训练，并启用了：

- target class weighting；
- target recall loss；
- target bbox/GIoU 降权；
- target envelope expand；
- HERD matcher bias；
- role loss；
- contrast loss；
- scale prior。

训练到约 99 epoch 后仍明显低于 baseline：

```text
best target_AP50-95 约 0.538954，显著低于 baseline 0.627896
epoch 99 附近 target_AP50-95 约 0.492672
```

结论：

```text
full fine-tune 会破坏 RT-DETRv2-L 已经学好的严格定位和 AP50-95。
```

原因判断：

- R@0.3、center-hit、boundary-tolerant recall 很高；
- 但标准 AP50-95 损伤严重；
- 说明边界容忍/高召回模块过强，破坏了严格 IoU 排序和定位质量。

下一轮 Codex 必须避免：

- 继续跑 full fine-tune 主线；
- 继续扩大 envelope；
- 降低 bbox/GIoU 约束；
- 用多尺度训练配 frozen detector eval，除非修 position embedding 尺寸问题。

---

## 7. 当前成功路线：HERD-HCPR

HERD-HCPR 全称：

```text
High-Confidence Priority Reliability
```

设计目的：

RT-DETRv2-L 已经接近普通 R50 天花板，因此 HERD 不再硬拔普通 R50，而是让目标类别在高置信区间保持更高 recall。

核心机制：

1. 冻结 RT-DETRv2-L 主 detector；
2. 只训练 `decoder.dec_logit_adapter` 和 `decoder.dec_role_head`；
3. 对可靠 target 匹配框提高高置信得分；
4. 对 hard confuser 抑制 target 高分；
5. 用 baseline logits 做 trust-region anchor；
6. 用 strict guarded metric 选择 checkpoint。

当前主配置：

```text
rtdetrv2_pytorch/configs/herd/herd_rtdetrv2_l_tqvgdc_high_conf_stable_confguard.yml
```

当前长训稳定性配置：

```text
rtdetrv2_pytorch/configs/herd/herd_rtdetrv2_l_tqvgdc_high_conf_stable_confguard_resume_long.yml
```

当前 strict 最终结果目录：

```text
PLEASE_SET_LOCAL_PATH
```

当前 strict 最终 checkpoint：

```text
PLEASE_SET_LOCAL_PATH
```

---

## 8. 当前最终结果：HERD-HCPR strict epoch19

最终整理目录：

```text
PLEASE_SET_LOCAL_PATH
```

选择规则：

```text
baseline-preserving HERD-HCPR validation selection;
selected by guarded_high_conf_strict_score
```

最佳 epoch：

```text
epoch 19
```

可训练参数：

```text
trainable_parameters: 413,496
total parameters: 43,156,908
主 detector 大部分参数冻结
```

标准 target 指标：

```text
target_AP50:
  baseline: 0.8027634496147247
  HERD:     0.8030374826722833
  delta:   +0.0002740330575585759

target_AP50-95:
  baseline: 0.6278962592233902
  HERD:     0.6280216346331202
  delta:   +0.00012537540973001082

target_Recall50_AR100:
  baseline: 0.9954409814323608
  HERD:     0.9954409814323608
  delta:    0.0

target_Recall50-95_AR100:
  baseline: 0.8568551061007958
  HERD:     0.8576729664014147
  delta:   +0.0008178603006188112
```

高置信 target recall：

```text
high-conf R@0.5 score >= 0.70:
  baseline: 0.7566371681415929
  HERD:     0.8119469026548672
  delta:   +0.05530973451327431
  relative: +7.31%

high-conf R@0.5 score >= 0.80:
  baseline: 0.6869469026548672
  HERD:     0.7699115044247787
  delta:   +0.0829646017699115
  relative: +12.08%

high-conf R@0.5 score >= 0.90:
  baseline: 0.43473451327433627
  HERD:     0.6880530973451328
  delta:   +0.2533185840707965
  relative: +58.27%
```

Confuser 指标：

```text
confuser_as_target_rate:
  baseline: 0.21665582303188027
  HERD:     0.18846237258729126
  delta:   -0.02819345044458901
  relative: -13.01%
```

Guarded strict score：

```text
guarded_high_conf_strict_score:
  baseline: 0.684429586670
  HERD:     0.780230546152
  delta:   +0.095800959482
  relative: +14.00%
```

当前科学解释：

```text
HERD-HCPR 不是简单抬分数。
高置信 recall 是 IoU >= 0.50 且同类匹配 GT 后计算；
同时 confuser_as_target_rate 下降；
R50 持平，R50-95 和 AP50-95 基本守住。
因此可以认为模型确实提高了目标建成遗产的高置信检测可靠性。
```

最终论文级结论仍建议在独立 test split 或第二数据集复验。

---

## 9. 长训稳定性实验

长训目录：

```text
PLEASE_SET_LOCAL_PATH
```

配置：

```text
rtdetrv2_pytorch/configs/herd/herd_rtdetrv2_l_tqvgdc_high_conf_stable_confguard_resume_long.yml
```

它从：

```text
HERD_DETECTION_PERFORMANCE_HIGH_CONF_STABLE_CONFGUARD/last.pth
```

真实 `resume` 到 epoch 28，用来验证高置信提升是否会长训后回落。

结论：

- epoch16-27 没有出现高置信 recall 掉回 baseline；
- R50 一直持平；
- R50-95 一直正增益；
- score70/80/90 仍保持高位；
- 但 epoch20 后 `target_AP50-95` 会有轻微负波动。

因此：

```text
长训证明 HCPR 不会快速崩；
但最终模型不应选 last epoch；
应使用 guarded_high_conf_strict_score 选择 AP/Recall 不掉且高置信提升的 checkpoint。
```

### 9.1 独立 rerun 复现实验

在 2026-05-11 又从 RT-DETRv2-L baseline checkpoint 重新开始跑了一次 HERD-HCPR 定向优化，不使用 resume，用于确认推荐 epoch 数和高置信提升是否可复现。

配置：

```text
rtdetrv2_pytorch/configs/herd/herd_rtdetrv2_l_tqvgdc_high_conf_stable_confguard_rerun.yml
```

结果目录：

```text
PLEASE_SET_LOCAL_PATH
```

报告文件：

```text
PLEASE_SET_LOCAL_PATH
```

本次 rerun 训练 28 个验证点，日志 epoch 为 `0-27`。Best checkpoint 出现在日志 `epoch=21`，相当于从 1 开始数的第 22 个 epoch。

Best epoch21 对 baseline：

```text
target_AP50-95_delta:              +0.0003191475929306131
target_Recall50_AR100_delta:        0.0
target_Recall50-95_AR100_delta:    +0.0008178603006188112

high-conf R@0.5 score>=0.70 delta: +0.053097345132743445
high-conf R@0.5 score>=0.80 delta: +0.08185840707964598
high-conf R@0.5 score>=0.90 delta: +0.254424778761062

confuser_as_target_rate_delta:     -0.036868358273693336
guarded_high_conf_strict_score_delta: +0.09555722672503575
```

稳定性结论：

```text
epoch14-27 平均：
target_AP50-95_delta:              +0.0002055541713545304
target_Recall50_AR100_delta:        0.0
target_Recall50-95_AR100_delta:    +0.0008178603006188112
score>=0.70 recall delta:          +0.05199115044247793
score>=0.80 recall delta:          +0.08130530973451322
score>=0.90 recall delta:          +0.25276548672566373
confuser_as_target_rate_delta:     -0.037518976360876144
```

因此当前推荐：

```text
HCPR 定向优化建议 max epoch 约 24；
16 epoch 通常已经进入稳定收益区；
20-24 epoch 更适合作为正式训练上限；
最终必须使用 guarded_high_conf_strict_score 选择 best.pth；
不要直接使用 last.pth。
```

### 9.2 150 epoch 正式长程定向优化

用户随后要求从 RT-DETRv2-L 训练好的 baseline 模型开始，完整跑一轮 150 epoch HERD-HCPR 定向优化，并把最终 performance、逐 epoch 指标和曲线图都保存到 `NEW_DEVELOPED_MODEL_PERFORMACE`。

本次长训配置：

```text
rtdetrv2_pytorch/configs/herd/herd_rtdetrv2_l_tqvgdc_high_conf_stable_confguard_e150.yml
```

结果目录：

```text
PLEASE_SET_LOCAL_PATH
```

该目录包含：

```text
best.pth
last.pth
performance_summary.json
performance_summary.csv
per_class_metrics.csv
per_class_metrics_latest.csv
train_results.jsonl
epoch_metrics.csv
key_classes_epoch_metrics.csv
HERD_HCPR_E150_SUMMARY.md
plots/summary_dashboard.png
plots/target_standard_metrics.png
plots/high_conf_recall.png
plots/high_conf_recall_delta.png
plots/confuser_and_strict_score.png
train_config.yml
train_stdout.log
train_stderr.log
```

训练完整跑到日志 epoch `0-149`，共 150 个验证点，没有训练进程残留。

Best checkpoint：

```text
best epoch: 111
best metric: guarded_high_conf_strict_score
```

Best epoch111 相对 RT-DETRv2-L baseline：

```text
target_AP50-95_delta:              +0.000703616657
target_Recall50_AR100_delta:        0.0
target_Recall50-95_AR100_delta:    +0.000817860301

high-conf R@0.5 score>=0.70 delta: +0.058628318584
high-conf R@0.5 score>=0.80 delta: +0.092920353982
high-conf R@0.5 score>=0.90 delta: +0.264380530973

confuser_as_target_rate_delta:     -0.021253524181
guarded_high_conf_strict_score_delta: +0.102773658231
```

Last epoch149 相对 RT-DETRv2-L baseline：

```text
target_AP50-95_delta:              +0.000756491016
target_Recall50_AR100_delta:        0.0
target_Recall50-95_AR100_delta:    +0.000817860301

high-conf R@0.5 score>=0.70 delta: +0.057522123894
high-conf R@0.5 score>=0.80 delta: +0.090707964602
high-conf R@0.5 score>=0.90 delta: +0.262168141593

confuser_as_target_rate_delta:     -0.019518542615
guarded_high_conf_strict_score_delta: +0.101253965486
```

长训分段平均表现：

```text
epoch0-149 平均：
target_AP50-95_delta:              +0.000467361861
target_Recall50_AR100_delta:        0.0
target_Recall50-95_AR100_delta:    +0.000832688624
score>=0.70 recall delta:          +0.054749262537
score>=0.80 recall delta:          +0.087463126844
score>=0.90 recall delta:          +0.258038348083
confuser_as_target_rate_delta:     -0.021856430275

epoch64-111 平均：
target_AP50-95_delta:              +0.000603306371
score>=0.70 recall delta:          +0.056992072271
score>=0.80 recall delta:          +0.089993547198
score>=0.90 recall delta:          +0.261684181416

epoch112-149 平均：
target_AP50-95_delta:              +0.000707553608
score>=0.70 recall delta:          +0.057289240801
score>=0.80 recall delta:          +0.090475081509
score>=0.90 recall delta:          +0.262168141593
```

150 epoch 长训结论：

```text
HERD-HCPR 没有出现“早期好看、后期回落到 baseline”的问题；
R50 全程保持 baseline；
R50-95 全程保持正增益；
高置信 recall 在后半程仍保持强正增益；
低学习率长尾阶段还能刷新 best，最终 best 在 epoch111；
正式部署仍建议用 best.pth，而不是盲目使用 last.pth。
```

### 9.3 核心模块 Ablation 实验

用户要求自主实现核心模块 ablation，并重点回答“蒸馏/锚定前后有没有意义”。已完成。

结果目录：

```text
PLEASE_SET_LOCAL_PATH
```

报告：

```text
PLEASE_SET_LOCAL_PATH
```

总表：

```text
PLEASE_SET_LOCAL_PATH
```

曲线图：

```text
PLEASE_SET_LOCAL_PATH
PLEASE_SET_LOCAL_PATH
PLEASE_SET_LOCAL_PATH
PLEASE_SET_LOCAL_PATH
PLEASE_SET_LOCAL_PATH
```

实验设置：

```text
所有 ablation 均从 RT-DETRv2-L baseline best.pth 出发；
每组训练 24 epoch；
不 early stop；
最终按 guarded_high_conf_strict_score 选 best.pth；
```

实验组：

```text
role_only_no_adapter_e24:
  只训练 role head，不训练 logit adapter。

no_high_conf_priority_e24:
  去掉 HERD-HCPR 高置信优先损失。

no_baseline_anchor_e24:
  去掉 baseline-anchored trust region / 蒸馏式锚定。

no_role_fusion_e24:
  去掉 role loss、role head 训练和 post role-score fusion。

no_confuser_guard_e24:
  去掉 hard-confuser 抑制分支。

full_hcpr_e24:
  完整 HERD-HCPR。
```

Best checkpoint 对 baseline 的关键 delta：

```text
role_only_no_adapter_e24:
  target_AP50-95_delta: -0.000003
  R50-95_delta:         -0.000144
  score80_delta:        +0.042035
  score90_delta:        +0.196903
  confuser_delta:       -0.005856
  strict_delta:         +0.044084

no_high_conf_priority_e24:
  target_AP50-95_delta: +0.000464
  R50-95_delta:         +0.000818
  score80_delta:        +0.058628
  score90_delta:        +0.238938
  confuser_delta:       -0.034483
  strict_delta:         +0.071654

no_baseline_anchor_e24:
  target_AP50-95_delta: +0.001398
  R50-95_delta:         +0.001661
  score80_delta:        +0.077434
  score90_delta:        +0.266593
  confuser_delta:       -0.020820
  strict_delta:         +0.095891
  注意：best 在 epoch4，但 last strict_delta 掉到 +0.032008。

no_role_fusion_e24:
  target_AP50-95_delta: +0.000759
  R50-95_delta:         +0.000818
  score80_delta:        +0.040929
  score90_delta:        +0.070796
  confuser_delta:       -0.022555
  strict_delta:         +0.049111

no_confuser_guard_e24:
  target_AP50-95_delta: +0.000643
  R50-95_delta:         +0.003288
  score80_delta:        +0.076327
  score90_delta:        +0.254425
  confuser_delta:       -0.011494
  strict_delta:         +0.095167

full_hcpr_e24:
  target_AP50-95_delta: +0.000282
  R50-95_delta:         +0.000818
  score80_delta:        +0.084071
  score90_delta:        +0.255531
  confuser_delta:       -0.027326
  strict_delta:         +0.096263
  last strict_delta:    +0.096263
```

Ablation 结论：

```text
dec_logit_adapter:
  role-only 明显弱于 full，说明 adapter 是高置信提升的直接执行器。

high_conf_priority:
  去掉后 score70/80/strict 明显弱于 full，说明 HCPR loss 是主要收益来源之一。

baseline_anchor / distillation-like trust region:
  无 anchor 的早期峰值很强，但 last 明显回落；
  full 的 best 与 last 接近，说明 anchor 的核心意义是稳定训练轨迹、防止后期漂移。

role head / role fusion:
  去掉后 score90 只剩约 +0.070796，说明 role 语义对最高置信段尤其重要。

confuser guard:
  去掉后 confuser_as_target_rate 下降幅度只有 -0.011494；
  full 可到 -0.027326，说明该模块确实服务于低混淆目标。

guarded_high_conf_strict_score:
  用于防止只追求高置信数字而牺牲 AP/R；
  所有最终模型应看 best.pth，不盲用 last.pth。
```

---

## 10. 关键新增/修改文件

### 新增/核心 HERD 文件

```text
rtdetrv2_pytorch/src/zoo/rtdetr/herd_utils.py
rtdetrv2_pytorch/src/zoo/rtdetr/herd_reporting.py
rtdetrv2_pytorch/tools/herd_prepare_dataset.py
rtdetrv2_pytorch/tools/herd_fusion_grid_search.py
rtdetrv2_pytorch/tools/herd_formalize_best.py
rtdetrv2_pytorch/tools/herd_tta_eval.py
rtdetrv2_pytorch/tools/herd_compare_high_confidence.py
rtdetrv2_pytorch/tools/herd_build_pipeline.py
rtdetrv2_pytorch/tools/herd_ablation_report.py
rtdetrv2_pytorch/tools/run_herd_pipeline.ps1
rtdetrv2_pytorch/tools/run_herd_ablation_tqvgdc.ps1
rtdetrv2_pytorch/tools/watch_herd_epoch_metrics.ps1
```

### 关键配置

```text
rtdetrv2_pytorch/configs/herd/herd_rtdetrv2_l_tqvgdc_high_conf.yml
rtdetrv2_pytorch/configs/herd/herd_rtdetrv2_l_tqvgdc_high_conf_stable.yml
rtdetrv2_pytorch/configs/herd/herd_rtdetrv2_l_tqvgdc_high_conf_stable_confguard.yml
rtdetrv2_pytorch/configs/herd/herd_rtdetrv2_l_tqvgdc_high_conf_stable_confguard_e150.yml
rtdetrv2_pytorch/configs/herd/herd_rtdetrv2_l_tqvgdc_high_conf_stable_confguard_rerun.yml
rtdetrv2_pytorch/configs/herd/herd_rtdetrv2_l_tqvgdc_high_conf_stable_confguard_resume_long.yml
rtdetrv2_pytorch/configs/herd/herd_rtdetrv2_l_tqvgdc_high_conf_longhold.yml
rtdetrv2_pytorch/configs/herd/pipeline_task_tqvgdc_example.yml
rtdetrv2_pytorch/configs/herd/ablations/herd_ablation_full_hcpr_e24.yml
rtdetrv2_pytorch/configs/herd/ablations/herd_ablation_no_high_conf_priority_e24.yml
rtdetrv2_pytorch/configs/herd/ablations/herd_ablation_no_baseline_anchor_e24.yml
rtdetrv2_pytorch/configs/herd/ablations/herd_ablation_no_role_fusion_e24.yml
rtdetrv2_pytorch/configs/herd/ablations/herd_ablation_no_confuser_guard_e24.yml
rtdetrv2_pytorch/configs/herd/ablations/herd_ablation_role_only_no_adapter_e24.yml
```

### 修改过的核心代码

```text
rtdetrv2_pytorch/src/zoo/rtdetr/matcher.py
rtdetrv2_pytorch/src/zoo/rtdetr/rtdetrv2_decoder.py
rtdetrv2_pytorch/src/zoo/rtdetr/rtdetrv2_criterion.py
rtdetrv2_pytorch/src/zoo/rtdetr/rtdetr_postprocessor.py
rtdetrv2_pytorch/src/zoo/rtdetr/rtdetr.py
rtdetrv2_pytorch/src/solver/_solver.py
rtdetrv2_pytorch/src/solver/det_engine.py
rtdetrv2_pytorch/src/solver/det_solver.py
```

### 重要新增机制

```text
dec_logit_adapter:
  零初始化、小规模 target-aware logit 校准器。

dec_role_head:
  学习 target / hard_confuser / other / background query role。

loss_high_conf_priority:
  对可靠 target 匹配提高高置信分数；
  对 hard confuser 抑制 target 高分。

loss_baseline_anchor:
  baseline-anchored trust region；
  防止 adapter 偏离 RT-DETRv2-L 太远。

guarded_high_conf_strict_score:
  strict checkpoint selection；
  奖励高置信 recall，同时惩罚 AP/Recall 低于 baseline。
```

---

## 11. 当前清理后的目录结构

`PLEASE_SET_LOCAL_PATH

```text
HERD-RTDETRv2
HERD_DETECTION_PERFORMANCE_HIGH_CONF_STABLE
HERD_DETECTION_PERFORMANCE_HIGH_CONF_STABLE_CONFGUARD
HERD_DETECTION_PERFORMANCE_HIGH_CONF_STABLE_CONFGUARD_RERUN
HERD_DETECTION_PERFORMANCE_HIGH_CONF_STABLE_CONFGUARD_RESUME_LONG
HERD_DETECTION_PERFORMANCE_HIGH_CONF_STABLE_CONFGUARD_RESUME_LONG_STRICT
HERD_HIGHCONF_DIRECT_COMPARE_TQVGDC
```

旧探索/中间目录已归档到同级目录：

```text
PLEASE_SET_LOCAL_PATH
```

不要误以为旧结果被删除，它们只是迁移归档。

---

## 12. 两份说明文档

已经新增两份中文为主的说明文档：

```text
PLEASE_SET_LOCAL_PATH
PLEASE_SET_LOCAL_PATH
```

用途：

```text
HERD_HCPR_METHOD_EXPLANATION.md:
  偏论文方法说明；
  解释 HCPR、BATR、目标/混淆类别机制、高置信 recall 和为什么不是数字游戏。

HERD_APPLICATION_TRAINING_GUIDE.md:
  偏应用和训练手册；
  解释如何配置新数据集、如何声明已有 baseline、两阶段 epoch 设置、目标类别如何参与训练、如何选择 final checkpoint。
```

如果新 Codex 需要理解方法，应先读这两份文档。

---

## 13. 一键 pipeline 用法

任务模板：

```text
rtdetrv2_pytorch/configs/herd/pipeline_task_tqvgdc_example.yml
```

关键字段：

```yaml
dataset_name: tqvgdc_chn

train_images: ...
val_images: ...
train_ann: ...
val_ann: ...

class_names: [NSV, SB, NCV, NBV, WB, MG, WV, TG]
target_class_names: [NSV, NCV]
hard_confuser_names: [NBV, MG, TG, WV, SB, WB]
other_class_names: []

baseline:
  epochs: 200
  existing_checkpoint: ""
  existing_performance_dir: ""

hcpr:
  epochs: 16
  best_metric: guarded_high_conf_strict_score
  early_stop_metric: guarded_high_conf_strict_score
  early_stop_min_epoch: 9
  early_stop_patience: 6
```

### 没有 baseline 时

保持：

```yaml
baseline:
  existing_checkpoint: ""
  existing_performance_dir: ""
```

运行：

```powershell
cd PLEASE_SET_LOCAL_PATH

powershell -ExecutionPolicy Bypass -File ./tools/run_herd_pipeline.ps1 `
  -TaskConfig ./configs/herd/pipeline_task_tqvgdc_example.yml `
  -Device cuda
```

Pipeline 会：

1. 统计 scale priors；
2. 生成 baseline config；
3. 训练 RT-DETRv2-L baseline；
4. 生成 baseline metrics；
5. 生成 HERD-HCPR config；
6. 加载 baseline best；
7. 训练 HERD-HCPR；
8. 输出 final HERD checkpoint 和 performance dir。

### 已有 baseline 时

填写：

```yaml
baseline:
  existing_checkpoint: PLEASE_SET_LOCAL_PATH
  existing_performance_dir: PLEASE_SET_LOCAL_PATH
```

`existing_performance_dir` 必须包含：

```text
performance_summary.json
per_class_metrics.csv
```

运行同样命令，pipeline 会自动跳过 baseline 训练。

也可以显式使用：

```powershell
powershell -ExecutionPolicy Bypass -File ./tools/run_herd_pipeline.ps1 `
  -TaskConfig ./configs/herd/pipeline_task_tqvgdc_example.yml `
  -Device cuda `
  -SkipBaseline
```

### 只生成配置不训练

```powershell
powershell -ExecutionPolicy Bypass -File ./tools/run_herd_pipeline.ps1 `
  -TaskConfig ./configs/herd/pipeline_task_tqvgdc_example.yml `
  -OnlyBuild
```

### 同时生成 high-confidence direct compare

```powershell
powershell -ExecutionPolicy Bypass -File ./tools/run_herd_pipeline.ps1 `
  -TaskConfig ./configs/herd/pipeline_task_tqvgdc_example.yml `
  -Device cuda `
  -RunDirectCompare
```

---

## 14. 推荐 epoch 设置

### RT-DETRv2-L baseline 阶段

默认：

```yaml
baseline:
  epochs: 200
  early_stop_min_epoch: 60
  early_stop_patience: 18
  early_stop_metric: target_AP50-95
```

小数据集：

```text
epochs: 100-150
early_stop_min_epoch: 40-50
```

大数据集：

```text
epochs: 200-250
early_stop_min_epoch: 60-80
```

Baseline 选点优先看：

```text
target_AP50-95
target_Recall50_AR100
target_Recall50-95_AR100
```

### HERD-HCPR 阶段

推荐：

```yaml
hcpr:
  epochs: 16
  early_stop_min_epoch: 9
  early_stop_patience: 6
  best_metric: guarded_high_conf_strict_score
```

经验：

```text
正式训练：12-16 epoch
稳定性验证：可 resume 到 24-28 epoch
最终选点：不要按 last epoch，按 guarded_high_conf_strict_score
```

TQVGDC：

```text
epoch 9:
  AP 更保守稳定。

epoch 19:
  high-conf recall 和 confuser 更好；
  strict score 最健康。

epoch 20 后:
  high-conf 仍强；
  target_AP50-95 有轻微负波动。
```

---

## 15. 目标类别在训练初期如何使用

### Baseline 阶段

Baseline 仍是标准 RT-DETRv2-L 检测器训练，不直接改 loss 偏置 target。

但 `target_class_names` 从一开始就用于：

- target metrics 统计；
- baseline checkpoint 选择；
- baseline-vs-HERD 对照；
- 后续 HERD-HCPR 的 target baseline。

逻辑：

```text
target_class_names -> target metrics -> target_AP50-95 checkpoint selection
```

### HERD-HCPR 阶段

HERD-HCPR 直接使用 target/confuser 类别参与训练：

```text
class -> role:
  target
  hard_confuser
  other
  background
```

从第一个 epoch 开始：

- 识别 target GT 匹配；
- 识别 hard-confuser GT 匹配；
- 对可靠 target 匹配提高高置信分数；
- 对 hard confuser 抑制 target 高分；
- role head 学 target/confuser/background query；
- baseline-anchor 限制 adapter 不偏离 RT-DETRv2-L 太远。

高置信 loss 有 warmup：

```yaml
high_conf_warmup_epochs: 5
```

这能避免一开始过猛导致后期回落。

---

## 16. 重要命令

进入 PyTorch 目录：

```powershell
cd PLEASE_SET_LOCAL_PATH
```

运行 stable-confguard：

```powershell
powershell -ExecutionPolicy Bypass -File ./tools/run_herd_high_conf_stable_confguard_training_tqvgdc.ps1
```

运行 stable-confguard long resume：

```powershell
powershell -ExecutionPolicy Bypass -File ./tools/run_herd_high_conf_stable_confguard_resume_long_tqvgdc.ps1
```

监控 epoch 指标：

```powershell
powershell -NoLogo -NoProfile -ExecutionPolicy Bypass `
  -File ./tools/watch_herd_epoch_metrics.ps1 `
  -PerformanceDir PLEASE_SET_LOCAL_PATH
  -BaselineDir PLEASE_SET_LOCAL_PATH
  -PollSeconds 15
```

Formalize 某个 checkpoint：

```powershell
PLEASE_SET_LOCAL_PATH
  -c configs/herd/herd_rtdetrv2_l_tqvgdc_high_conf_stable_confguard_resume_long.yml `
  --checkpoint <checkpoint_path> `
  --performance-dir <performance_dir> `
  --best-epoch <epoch> `
  --train-loss <train_loss> `
  --model-name "HERD-RTDETRv2-L HCPR ..."
```

---

## 17. 使用最终模型测试/推理

当前 TQVGDC strict checkpoint：

```text
PLEASE_SET_LOCAL_PATH
HERD_DETECTION_PERFORMANCE_HIGH_CONF_STABLE_CONFGUARD_RESUME_LONG_STRICT/best.pth
```

对应 config：

```text
rtdetrv2_pytorch/configs/herd/herd_rtdetrv2_l_tqvgdc_high_conf_stable_confguard_resume_long.yml
```

注意：

```text
不要把 HERD checkpoint 配普通 RT-DETR config 使用。
HERD checkpoint 包含 dec_logit_adapter 和 dec_role_head，
普通 RT-DETR config 没有这些结构。
```

---

## 18. 仍需注意的坑

必须避免：

- 回到 full fine-tune 主线；
- 把 NSV/NCV 写死进代码；
- 只看 overall mAP，不看 target 指标；
- 用最后一个 epoch 当最终模型；
- 高置信 recall 提升但 AP50-95 明显下降仍认为成功；
- hard confuser rate 上升仍认为成功；
- 冻结 detector eval 时使用多尺度训练，可能触发 position embedding 尺寸错误。

当前 train 固定输入尺度：

```yaml
train_dataloader:
  collate_fn:
    type: BatchImageCollateFunction
    scales: [960]
```

之前多尺度 frozen-detector eval 报错：

```text
RuntimeError: The size of tensor a (1089) must match the size of tensor b (900) at non-singleton dimension 1
```

---

## 19. 新 Codex 接手建议

新聊天窗口建议按这个顺序读：

1. `HERD_NEXT_CHAT_HANDOFF.md`
2. `HERD_HCPR_METHOD_EXPLANATION.md`
3. `HERD_APPLICATION_TRAINING_GUIDE.md`
4. 当前 final result：

```text
PLEASE_SET_LOCAL_PATH
PLEASE_SET_LOCAL_PATH
```

如果继续开发，优先方向：

1. 独立 test split 或第二数据集复验；
2. THPD smoke test / migration test；
3. 把 direct high-conf compare 集成到论文表格；
4. 完善一键 pipeline 的 final formalize 功能；
5. 可探索轻量 TTA，但不要破坏当前 HCPR 主线。

不建议：

```text
继续盲目改 loss 或重新 full fine-tune。
```

---

## 20. 当前一句话总结

HERD-RTDETRv2 当前最有说服力的贡献是：

> 在强 RT-DETRv2-L 基线基础上，HERD-HCPR 通过基线锚定的目标感知 logit 校准和 target/confuser role 解耦，在保持普通 R50 和定位质量基本不变的前提下，显著提高用户指定建成遗产目标类别在高置信区间的检测召回，并降低 hard confuser 被误判为 target 的比例。

TQVGDC 当前最关键结果：

```text
score >= 0.70 high-conf R@0.5: +5.53 个百分点
score >= 0.80 high-conf R@0.5: +8.30 个百分点
score >= 0.90 high-conf R@0.5: +25.33 个百分点
confuser_as_target_rate:       -2.82 个百分点
target_R50:                    持平 baseline
target_R50-95:                 +0.000818
target_AP50-95:                +0.000125
```

这不是单纯把分数抬高，因为高置信 recall 需要同类 GT 匹配且 IoU >= 0.50，同时 hard confuser rate 下降，说明模型确实更可靠地识别了用户指定的目标建成遗产类别。
