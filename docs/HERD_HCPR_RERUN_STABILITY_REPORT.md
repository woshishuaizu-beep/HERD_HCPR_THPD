# HERD-HCPR 从 RT-DETRv2-L 基线重新定向优化复现实验报告

> 本报告记录一次独立复现实验：从 RT-DETRv2-L baseline checkpoint 重新开始，只进行 HERD-HCPR 定向高置信优化，用于判断推荐训练 epoch 数、高置信区间 recall 提升幅度，以及长训是否会回落。

## 1. 实验目的

用户的核心目标不是简单提高 overall mAP，而是：

- 在用户指定目标类别 `NSV, NCV` 上提高高置信区间 recall；
- 保持 `target_Recall50_AR100` 基本不低于 RT-DETRv2-L baseline；
- 尽量保持或提高 `target_AP50-95` 和 `target_Recall50-95_AR100`；
- 降低 hard confuser 被误判为 target 的比例；
- 检查训练是否存在“早期很好，后期回落甚至低于 baseline”的问题。

## 2. 实验设置

工作目录：

```text
PLEASE_SET_LOCAL_PATH
```

训练配置：

```text
rtdetrv2_pytorch/configs/herd/herd_rtdetrv2_l_tqvgdc_high_conf_stable_confguard_rerun.yml
```

输出目录：

```text
PLEASE_SET_LOCAL_PATH
```

加载的 RT-DETRv2-L baseline：

```text
PLEASE_SET_LOCAL_PATH
```

训练策略：

- 冻结主检测器；
- 只训练 `decoder.dec_logit_adapter` 和 `decoder.dec_role_head`；
- 使用 `loss_high_conf_priority` 提升目标类别高置信可靠性；
- 使用 `loss_baseline_anchor` 限制 logit 相对 baseline 漂移；
- 使用 `guarded_high_conf_strict_score` 选择 best checkpoint；
- 最多训练 28 个验证点，日志 epoch 为 `0-27`。

## 3. Baseline 指标

RT-DETRv2-L baseline 的目标类别均值：

```text
target_AP50-95:              0.6278962592233902
target_Recall50_AR100:       0.9954409814323608
target_Recall50-95_AR100:    0.8568551061007958

high-conf R@0.5 score >=0.70: 0.7566371681415929
high-conf R@0.5 score >=0.80: 0.6869469026548672
high-conf R@0.5 score >=0.90: 0.43473451327433627

confuser_as_target_rate:      0.21665582303188027
guarded_high_conf_strict_score: 0.684429586670
```

## 4. 最佳结果

本次复现实验的 best checkpoint 出现在日志 `epoch=21`。

如果按人类习惯从 1 开始数，它相当于第 22 个 epoch 验证点。

```text
best epoch: 21
checkpoint: best.pth
```

与 baseline 对比：

```text
target_AP50-95:
  baseline: 0.6278962592233902
  HERD:     0.6282154068163208
  delta:   +0.0003191475929306131

target_Recall50_AR100:
  baseline: 0.9954409814323608
  HERD:     0.9954409814323608
  delta:    0.0

target_Recall50-95_AR100:
  baseline: 0.8568551061007958
  HERD:     0.8576729664014147
  delta:   +0.0008178603006188112

high-conf R@0.5 score >=0.70:
  baseline: 0.7566371681415929
  HERD:     0.8097345132743363
  delta:   +0.053097345132743445

high-conf R@0.5 score >=0.80:
  baseline: 0.6869469026548672
  HERD:     0.7688053097345132
  delta:   +0.08185840707964598

high-conf R@0.5 score >=0.90:
  baseline: 0.43473451327433627
  HERD:     0.6891592920353983
  delta:   +0.254424778761062

confuser_as_target_rate:
  baseline: 0.21665582303188027
  HERD:     0.17978746475818694
  delta:   -0.036868358273693336

guarded_high_conf_strict_score:
  baseline: 0.684429586670
  HERD:     0.7799868133950357
  delta:   +0.09555722672503575
```

## 5. 稳定性观察

训练早期已经有效：

- epoch0：score>=0.90 已经比 baseline 高 `+0.204646`；
- epoch3：score>=0.90 达到 `+0.245575`；
- epoch7：score>=0.90 达到 `+0.259956`，并且 strict score 明显高于 baseline。

训练中后段没有回落到 baseline：

```text
epoch14-27 平均表现：

target_AP50-95_delta:           +0.0002055541713545304
target_Recall50_AR100_delta:     0.0
target_Recall50-95_AR100_delta: +0.0008178603006188112
score>=0.70 recall delta:       +0.05199115044247793
score>=0.80 recall delta:       +0.08130530973451322
score>=0.90 recall delta:       +0.25276548672566373
confuser_as_target_rate delta:  -0.037518976360876144
```

这说明在 14-27 epoch 区间，高置信 recall 并没有像之前失败路线那样逐步收紧并跌回 baseline。

最后一个验证点 `epoch=27`：

```text
target_AP50-95_delta:           -0.0000670489441519928
target_Recall50_AR100_delta:     0.0
target_Recall50-95_AR100_delta: +0.0008178603006188112
score>=0.70 recall delta:       +0.053097345132743445
score>=0.80 recall delta:       +0.0829646017699115
score>=0.90 recall delta:       +0.254424778761062
confuser_as_target_rate delta:  -0.037735849056603765
strict score delta:             +0.09379545016391277
```

最后一轮的高置信提升仍然很强，但 `target_AP50-95` 已经轻微低于 baseline。因此最终模型应使用 `best.pth`，不建议使用 `last.pth`。

## 6. 推荐训练 epoch 数

根据本次完整复现实验，推荐：

```text
常规 HCPR 定向优化：
  max epoch: 24
  early_stop_min_epoch: 14
  early_stop_patience: 6
  best metric: guarded_high_conf_strict_score

如果只想快速得到稳定收益：
  训练到 16 epoch 通常已经进入稳定平台。

如果想更充分地寻找最佳点：
  训练到 24 epoch 更稳妥。

不建议：
  盲目训练到 28 epoch 以上后直接使用 last.pth。
```

本次复现实验 best 出现在日志 `epoch=21`，但 epoch14-24 的 strict score 都很接近。因此实际使用时，最合理的策略是：

```text
跑 24 epoch 左右，然后按 guarded_high_conf_strict_score 选择 best.pth。
```

## 7. 结论

这次从 RT-DETRv2-L baseline 重新开始的定向优化确认了三件事：

1. HERD-HCPR 的高置信提升是可复现的，不是偶然单次结果。
2. 14-27 epoch 区间没有出现高置信 recall 跌回 baseline 的情况。
3. 最终应通过 `guarded_high_conf_strict_score` 选 best checkpoint，而不是用最后一个 epoch。

对 TQVGDC 的当前建议是：

```text
HERD-HCPR 定向优化 20-24 epoch 最理想；
16 epoch 已可得到稳定收益；
24 epoch 更适合作为正式训练上限；
最终模型使用 best.pth。
```
