# HERD-HCPR 从一张图像到高置信目标框的完整流程说明

本文用尽量直白的方式说明：

1. 一张遥感图像输入 HERD-RTDETRv2 后，如何一步步变成检测框；
2. RT-DETRv2-L baseline 先做了什么；
3. HERD-HCPR 的“定向优化”到底加在哪里；
4. 为什么最后能得到更多 `score >= 0.70/0.80/0.90` 的目标遗产检测框；
5. 训练时的数学目标是什么，推理时又真正执行了什么。

为了方便理解，下面默认以 TQVGDC 为例：

```text
target classes:
  NSV, NCV

hard confuser classes:
  NBV, MG, TG, WV, SB, WB
```

但 HERD-HCPR 本身不是写死这些类别的。它通过 YAML 中的：

```yaml
herd:
  class_names: [...]
  target_class_names: [...]
  hard_confuser_names: [...]
```

来决定哪些类别是 target，哪些类别是 hard confuser。

---

## 0. 最重要的一句话

HERD-HCPR 不是在推理时额外做一个复杂后处理，也不是简单把所有目标类别分数乘大。

它做的是：

```text
训练阶段:
  在 RT-DETRv2-L baseline 上冻结主检测器，
  只训练一个很小的 logit adapter 和一个 role head，
  让模型学会：
    正确 target 检测框的分数应该更可靠地进入高置信区间；
    hard confuser 不应该被推成高分 target。

推理阶段:
  一张图像仍然只前向通过一个检测器。
  只是这个检测器里面多了已经学好的 adapter 和 role head。
```

所以可以把 HERD-HCPR 理解成：

```text
RT-DETRv2-L baseline 负责找框和基础分类；
HERD-HCPR adapter 负责小幅校准 target/confuser 相关类别分数；
role head 负责判断每个 query 更像 target、hard confuser、other 还是 background；
baseline anchor 负责训练时不让校准偏离 baseline 太远。
```

---

## 1. 一张图像输入后，整体流程是什么

假设输入图像为：

```text
I: 一张遥感图像
```

最终我们希望得到：

```text
[(box_1, label_1, score_1),
 (box_2, label_2, score_2),
 ...]
```

其中 `box` 是检测框，`label` 是类别，`score` 是置信度。

对 HERD-HCPR 来说，我们特别关心：

```text
label 属于 NSV 或 NCV
并且 score >= 0.70 / 0.80 / 0.90
```

完整推理流程可以概括成：

```text
输入图像
  -> resize / normalize / batch 化
  -> RT-DETRv2-L backbone 提取多尺度特征
  -> hybrid encoder 融合多尺度特征
  -> transformer decoder 生成一组 object queries
  -> 每个 query 输出:
       bbox 预测
       baseline class logits
       role logits
       HERD logit correction
  -> adapted logits = baseline logits + HERD correction
  -> sigmoid 得到每个类别的 score
  -> role-score fusion 做轻量 score 修正
  -> top-k 选择最终检测结果
  -> 根据 score 阈值得到高置信 target 检测框
```

可以画成更短的流程图：

```text
Image
  |
  v
Preprocess
  |
  v
Backbone + Encoder
  |
  v
Decoder queries q_i
  |
  +--> bbox head -----------> box_i
  |
  +--> class head ----------> baseline logits z_base_i
  |
  +--> role head -----------> role logits r_i
  |
  +--> logit adapter -------> delta_i
                              |
                              v
                 z_adapt_i = z_base_i + delta_i
                              |
                              v
                  score_i = sigmoid(z_adapt_i)
                              |
                              v
                  role-score fusion
                              |
                              v
                  final boxes / labels / scores
```

---

## 2. 图像预处理：模型真正吃进去的不是原图文件

原始图像通常是一个高宽不固定的 RGB 图像。进入模型前，会被变成标准张量。

常见步骤包括：

1. 读取图像；
2. resize 到配置要求的尺寸；
3. 转成 tensor；
4. 归一化；
5. 加 batch 维度。

在当前 TQVGDC 配置中，评估尺寸为：

```yaml
eval_spatial_size: [960, 960]
```

所以可以粗略理解为：

```text
原图 I
  -> 调整到模型工作尺寸附近
  -> 得到张量 X

X 的形状大致为:
  [B, 3, H, W]

其中:
  B 是 batch size
  3 是 RGB 通道
  H, W 是模型输入高宽
```

这里有一个容易混淆的点：

```text
模型内部预测的 box 通常是归一化坐标，
例如中心点 x/y、宽 w、高 h 都在 0 到 1 之间。

最后输出给用户时，
postprocessor 会把它们还原到原始图像像素坐标。
```

---

## 3. RT-DETRv2-L baseline 做了什么

HERD-HCPR 是建立在 RT-DETRv2-L baseline 上的。所以先要理解 baseline 的基本检测过程。

### 3.1 Backbone：把图像变成特征图

输入图像张量为：

```text
X
```

backbone 会提取多尺度特征：

```text
F_1, F_2, F_3, ...
```

你可以把它们理解成：

```text
F_1: 分辨率较高，保留更多局部细节；
F_2: 分辨率中等；
F_3: 分辨率较低，但语义更强。
```

数学上可以写成：

```text
{F_l} = Backbone(X)
```

其中 `l` 表示不同尺度。

### 3.2 Encoder：融合多尺度上下文

RT-DETRv2 的 encoder 会把多尺度特征进一步融合，得到更适合 decoder 查询的 memory：

```text
M = Encoder({F_l})
```

可以直观理解为：

```text
backbone 负责看图；
encoder 负责整理图里的多尺度信息。
```

### 3.3 Query selection：挑出可能有目标的位置

RT-DETRv2 不是像传统滑窗那样逐个位置扫，而是使用一组 object queries。

每个 query 可以理解成一个“候选目标槽位”：

```text
q_1, q_2, ..., q_N
```

当前检测器会保留一批 top queries，例如 300 个：

```text
N = num_queries
```

每个 query 最后都可能输出：

```text
一个框 + 多个类别分数
```

### 3.4 Decoder：每个 query 逐层更新

decoder 会让每个 query 去看 encoder 的 memory，并逐层更新。

第 `i` 个 query 在 decoder 后得到隐藏特征：

```text
h_i
```

然后 RT-DETRv2-L baseline 用两个 head 预测：

```text
box_i = bbox_head(h_i)
z_base_i = class_head(h_i)
```

其中：

```text
box_i:
  第 i 个 query 的检测框

z_base_i:
  第 i 个 query 的 baseline 分类 logits
```

logits 不是概率。logits 要经过 sigmoid 才变成分数：

```text
s_base_i,k = sigmoid(z_base_i,k)
```

这里：

```text
i 表示第 i 个 query
k 表示第 k 个类别
s_base_i,k 表示第 i 个 query 属于第 k 类的置信度
```

---

## 4. HERD-HCPR 在 RT-DETRv2-L 后面加了什么

HERD-HCPR 没有改 RT-DETRv2-L 的主干定位路径。

它主要增加两个小模块：

```text
decoder.dec_logit_adapter
decoder.dec_role_head
```

对应代码中的训练策略是只让这些模块可训练：

```yaml
herd:
  freeze_detector: True
  trainable_param_patterns:
    - '^decoder/.dec_logit_adapter'
    - '^decoder/.dec_role_head'
```

这意味着：

```text
backbone 冻结；
encoder 冻结；
decoder 主体冻结；
bbox head 冻结；
原始 class head 冻结；

只训练:
  dec_logit_adapter
  dec_role_head
```

### 4.1 role head：判断 query 的角色

role head 不直接预测具体类别，而是预测“角色”。

HERD-HCPR 定义 4 种角色：

```text
target
hard_confuser
other
background
```

对第 `i` 个 query，role head 输出：

```text
r_i = role_head(h_i)
```

其中：

```text
r_i 是 4 维 logits
r_i,target 表示这个 query 像 target 的程度
r_i,hard_confuser 表示这个 query 像 hard confuser 的程度
r_i,other 表示它像其他类的程度
r_i,background 表示它像背景的程度
```

经过 softmax 后得到 role probability：

```text
p_role_i = softmax(r_i)
```

也就是：

```text
p_role_i,target
p_role_i,hard_confuser
p_role_i,other
p_role_i,background
```

直观例子：

```text
如果一个 query 框住了 NSV，
理想情况下 p_role_target 应该高。

如果一个 query 框住了 NBV / MG / TG / WV / SB / WB，
理想情况下 p_role_hard_confuser 应该高。

如果一个 query 没框住目标，
p_role_background 应该高。
```

### 4.2 logit adapter：对分类 logits 做小幅校准

baseline 分类头已经输出：

```text
z_base_i
```

HERD-HCPR 的 logit adapter 根据 query 特征 `h_i` 和 role 信息 `r_i` 输出一个修正量：

```text
delta_i = Adapter(h_i, r_i)
```

然后得到 HERD-HCPR 的最终 logits：

```text
z_adapt_i = z_base_i + delta_i
```

也就是：

```text
最终分类判断 = baseline 原判断 + 一个小的 target-aware 修正
```

这里的 `delta_i` 不是所有类别都随便改。adapter 内部有 class mask：

```text
只重点允许修正 target classes 和 hard confuser classes
```

对 TQVGDC 来说，主要就是：

```text
NSV, NCV, NBV, MG, TG, WV, SB, WB
```

更具体一点，adapter 可以理解成：

```text
delta_i = scale * mask * gate(h_i) * [feature_delta(h_i) + role_delta(softmax(r_i))]
```

其中：

```text
feature_delta(h_i):
  根据 query 视觉特征给出修正建议。

role_delta(softmax(r_i)):
  根据 role head 判断结果给出修正建议。

gate(h_i):
  一个 0 到 1 的门控，控制修正强度。

mask:
  限制主要修正 target/confuser 相关类别。

scale:
  限制整体修正幅度。
```

当前配置中有：

```yaml
logit_adapter_scale: 0.35
logit_adapter_zero_init: True
```

这两个设置很关键：

```text
logit_adapter_zero_init: True
  表示训练刚开始时 delta 接近 0。
  所以模型一开始几乎等于原始 RT-DETRv2-L baseline。

logit_adapter_scale: 0.35
  表示 adapter 的修正被缩放，
  不允许一上来就大幅改变 baseline 判断。
```

因此 HERD-HCPR 不是重新造一个分类器，而是在 baseline 周围做受约束的校准。

---

## 5. 一张图推理时，最终 score 是怎么来的

对第 `i` 个 query，第 `k` 个类别：

### 5.1 baseline 先给出原始 logit

```text
z_base_i,k = class_head(h_i)_k
```

### 5.2 HERD adapter 给出修正量

```text
delta_i,k = Adapter(h_i, r_i)_k
```

### 5.3 两者相加

```text
z_adapt_i,k = z_base_i,k + delta_i,k
```

### 5.4 sigmoid 变成类别分数

```text
s_i,k = sigmoid(z_adapt_i,k)
```

其中 sigmoid 定义为：

```text
sigmoid(x) = 1 / (1 + exp(-x))
```

所以：

```text
logit 越大，score 越接近 1；
logit 越小，score 越接近 0。
```

### 5.5 role-score fusion 做轻量修正

HERD-HCPR 还会在 postprocessor 中根据 role probability 轻量调整 score。

如果某个 query 的 target role probability 高，那么 target 类分数可以被轻微放大；
如果 hard-confuser role probability 高，那么 target 类分数会被轻微压低。

简化写法：

```text
s'_i,k = s_i,k * m_i,k
```

对 target 类别，乘子可以理解为：

```text
m_i,target = clamp(
    1
    + gain_target * p_role_i,target
    - suppress_target * p_role_i,hard_confuser,
    min_multiplier,
    max_multiplier
)
```

当前 strict confguard 配置中近似为：

```yaml
post_target_role_gain: 0.08
post_target_confuser_suppress: 0.025
post_score_min_multiplier: 0.85
post_score_max_multiplier: 1.25
```

意思是：

```text
如果 query 很像 target:
  target score 可以被轻微提高。

如果 query 很像 hard confuser:
  target score 会被轻微压低。

无论怎样，乘子都被限制在 0.85 到 1.25 之间，
避免后处理过度改分。
```

注意，这一步仍然不是粗暴抬分。它依赖 role head 的判断，而且乘子范围很小。

### 5.6 top-k 选择最终检测结果

RT-DETRv2 使用 focal-style 多标签分数，所以会把所有 query 和所有类别的 score 展开：

```text
score matrix:
  [num_queries, num_classes]

flatten:
  [num_queries * num_classes]
```

然后选 top-k：

```text
top detections = topk(s'_i,k)
```

每个 top-k 元素都能还原出：

```text
query id i
class id k
score s'_i,k
box box_i
```

最后将归一化 box 还原到原始图像像素坐标：

```text
box_pixel = box_normalized * original_image_size
```

于是得到最终输出：

```text
label = class_names[k]
score = s'_i,k
box = box_i in original image pixels
```

---

## 6. 高置信 target 检测框是怎么筛出来的

推理输出一堆检测框后，如果我们要看高置信 target 检测框，就筛选：

```text
label in {NSV, NCV}
score >= threshold
```

例如：

```text
score >= 0.70
score >= 0.80
score >= 0.90
```

可以写成：

```text
D_target(s) = {
  (box_i, label_i, score_i)
  |
  label_i in TargetClasses
  and score_i >= s
}
```

其中：

```text
s 可以是 0.70, 0.80, 0.90
```

如果用户关心最高置信结果，就看：

```text
D_target(0.90)
```

HERD-HCPR 的目标就是让更多“本来已经检测正确的 NSV/NCV”进入这个集合，同时不让 NBV/MG/TG/WV/SB/WB 被误推成 NSV/NCV。

---

## 7. 定向优化到底发生在哪里

这一节非常关键。

HERD-HCPR 的“定向优化”发生在训练阶段，不是在评估时临时改结果。

训练时有 GT 标注：

```text
ground truth boxes
ground truth labels
```

模型输出：

```text
predicted boxes
predicted logits
predicted roles
```

然后 Hungarian matcher 会把预测 query 和 GT 做匹配：

```text
query i <-> GT j
```

匹配后，HERD-HCPR 才知道：

```text
这个 query 是匹配到了 target GT？
这个 query 是匹配到了 hard confuser GT？
这个 query 的 IoU 够不够好？
这个 query 的中心点和 GT 中心近不近？
```

只有满足条件的 query 才会被用于高置信定向优化。

---

## 8. 什么叫“可靠 target 检测”

不是所有 target 预测都会被抬高。

HERD-HCPR 会先检查预测框质量。

对一个匹配上的 query `i` 和 GT `j`：

```text
预测框: b_i
GT 框: g_j
预测类别对应 GT 类别: y_j
```

计算 IoU：

```text
IoU_i = IoU(b_i, g_j)
```

计算中心点距离：

```text
center_l1_i = |cx_i - cx_j| + |cy_i - cy_j|
```

如果满足：

```text
IoU_i >= high_conf_min_iou
center_l1_i <= high_conf_max_center_l1
GT label y_j 属于 target classes
```

它才被认为是可靠 target 匹配。

当前 strict confguard 配置中：

```yaml
high_conf_min_iou: 0.45
high_conf_max_center_l1: 0.20
```

也就是：

```text
框和 GT 要有足够重叠；
中心不能偏太远；
类别必须是用户指定 target。
```

这样做的目的很明确：

```text
只提升“已经定位基本正确”的 target 框，
不鼓励错误框变成高分框。
```

---

## 9. L_high_conf_priority：把可靠 target 推入高置信区间

对可靠 target 匹配，HERD-HCPR 希望它的 target 类 score 不要太低。

设：

```text
y_i 是这个 GT 的真实类别
z_i,y_i 是 query i 在真实类别上的 adapted logit
p_i,y_i = sigmoid(z_i,y_i)
```

HERD-HCPR 会构造一个目标分数：

```text
q_i = max(high_conf_target_score, IoU_i ^ high_conf_score_power)
```

当前 strict confguard 配置中：

```yaml
high_conf_target_score: 0.79
high_conf_score_power: 0.5
```

所以：

```text
q_i = max(0.79, sqrt(IoU_i))
```

然后用 binary cross entropy 让预测概率靠近这个高目标：

```text
L_promote_i = BCEWithLogits(z_i,y_i, q_i)
```

BCEWithLogits 可以理解为：

```text
如果 p_i,y_i 低于 q_i，loss 会推动 z_i,y_i 变大；
如果 p_i,y_i 已经足够高，推动会变弱。
```

代码里还加了 focal 权重，让低分可靠 target 得到更强关注：

```text
L_promote_i =
  BCEWithLogits(z_i,y_i, q_i)
  * (1 - stopgrad(p_i,y_i)) ^ gamma
```

当前配置：

```yaml
high_conf_focal_gamma: 1.20
```

直观理解：

```text
已经高分的正确 target:
  不需要太多推动。

仍然低分的正确 target:
  更需要推动进入高置信区间。
```

这就是为什么 HERD-HCPR 对 `score >= 0.90` 的 recall 提升特别明显：

```text
它专门关注那些“框已经对了，但分数还不够高”的 target。
```

---

## 10. target 内部类别 margin：避免 NSV/NCV 之间互相抢分

TQVGDC 中 target 有两个：

```text
NSV
NCV
```

如果一个 GT 是 NSV，那么不仅希望 NSV 分数高，也不希望 NCV 分数超过它。

设：

```text
z_i,y 是真实 target 类别 logit
z_i,t 是其他 target 类别 logit
```

HERD-HCPR 加一个 margin：

```text
L_other_target_margin_i =
  max(0, margin_other_target + max_{t in Target, t != y}(z_i,t) - z_i,y)
```

当前配置：

```yaml
high_conf_other_target_margin: 0.08
```

直观意思：

```text
真实 target 类别的 logit
应该比其他 target 类别 logit 至少高一点。
```

这样可以减少：

```text
NSV 被高分预测成 NCV
或 NCV 被高分预测成 NSV
```

---

## 11. hard confuser guard：不让混淆类别变成高分 target

如果一个匹配上的 GT 是 hard confuser，例如：

```text
NBV, MG, TG, WV, SB, WB
```

HERD-HCPR 不希望它在 target 类别上得到高分。

设：

```text
TargetClasses = {NSV, NCV}
p_i,t = sigmoid(z_i,t)
```

对 hard confuser 匹配，取它对所有 target 类别的概率：

```text
p_i,target = {p_i,t | t in TargetClasses}
```

然后限制它们不要超过 ceiling：

```text
L_confuser_i =
  mean_{t in TargetClasses} max(0, p_i,t - ceiling)^2
```

当前 strict confguard 配置：

```yaml
high_conf_confuser_ceiling: 0.055
high_conf_confuser_weight: 1.00
```

直观意思：

```text
如果一个 query 匹配的是 hard confuser，
它可以正确预测自己的 confuser 类别，
但不应该在 NSV/NCV 上拿高分。
```

这就是 `confuser_as_target_rate` 能下降的核心原因之一。

---

## 12. role loss：让 query 明白自己是什么角色

role head 需要监督。

对匹配到 GT 的 query：

```text
如果 GT label 属于 target classes:
  role target = target

如果 GT label 属于 hard confuser classes:
  role target = hard_confuser

如果 GT label 属于 other classes:
  role target = other
```

对没有匹配到 GT 的 query：

```text
role target = background
```

role loss 是交叉熵：

```text
L_role = CrossEntropy(r_i, role_i)
```

当前配置中 role loss 对不同角色有权重：

```yaml
role_loss_weights:
  target: 2.50
  hard_confuser: 1.80
  other: 0.50
  background: 0.05
```

意思是：

```text
target 和 hard_confuser 更重要；
background query 很多，所以权重很低。
```

role head 的作用有两个：

```text
训练时:
  帮助模型学会 target/confuser/background 的 query-level 区分。

推理时:
  帮助 adapter 和 post role-score fusion 决定 target 分数该轻微提高还是压低。
```

---

## 13. priority margin：拉开 target 和 hard confuser 的 logit 间隔

HERD-HCPR 还会显式拉开 target 和 hard confuser 的分数间隔。

### 13.1 对 target GT

如果 query 匹配到 target GT，真实类别 logit 应该高于 hard confuser 类别 logit。

设：

```text
z_i,y 是真实 target 类别 logit
z_i,c 是 hard confuser 类别 logit
```

loss：

```text
L_margin_target_i =
  mean_{c in HardConfuserTopK}
  max(0, margin + z_i,c - z_i,y)
```

### 13.2 对 hard confuser GT

如果 query 匹配到 hard confuser GT，真实 confuser 类别 logit 应该高于 target 类别 logit。

```text
L_margin_confuser_i =
  mean_{t in TargetTopK}
  max(0, margin + z_i,t - z_i,y)
```

当前配置：

```yaml
priority_margin: 0.15
priority_margin_topk: 3
```

直观意思：

```text
target 和 hard confuser 不只是各自分类正确，
还要在 logit 上拉开一点距离。
```

---

## 14. baseline anchor：为什么不会把 baseline 破坏掉

如果只训练 adapter 去追求高置信 recall，可能出现一个风险：

```text
adapter 越改越大；
target score 被过度抬高；
hard confuser 也可能被推成 target；
AP50-95 或 R50-95 开始下降。
```

所以 HERD-HCPR 加了 baseline anchor，也就是 HERD-BATR。

训练时模型会同时保留：

```text
z_base_i:
  冻结的 RT-DETRv2-L 原始 logits

z_adapt_i:
  adapter 修正后的 logits
```

二者差值：

```text
Delta_i,k = z_adapt_i,k - z_base_i,k
```

如果差值在信任半径内，不惩罚；
如果超过信任半径，惩罚超过部分：

```text
L_trust =
  mean_{i,k}
  w_k * max(0, |Delta_i,k| - radius)^2
```

当前 strict confguard 配置：

```yaml
anchor_logit_trust_radius: 0.18
anchor_target_weight: 1.00
anchor_confuser_weight: 1.45
anchor_other_weight: 0.00
```

意思是：

```text
target 类别的 logit 修正要受限制；
hard confuser 类别的 logit 修正限制更强；
other 类别基本不作为重点约束。
```

### 14.1 target floor：不能把 target 弄得比 baseline 更差

对于匹配到 target GT 的 query，HERD-HCPR 还要求：

```text
当前 target score 不应明显低于 baseline target score。
```

设：

```text
p_base_i,y = sigmoid(z_base_i,y)
p_adapt_i,y = sigmoid(z_adapt_i,y)
```

则：

```text
floor_i = p_base_i,y - slack
```

loss：

```text
L_target_floor_i =
  max(0, floor_i - p_adapt_i,y)^2
```

当前配置：

```yaml
anchor_target_floor_slack: 0.01
```

意思是：

```text
target score 可以有极小浮动，
但不应该明显低于 baseline。
```

### 14.2 confuser target ceiling：hard confuser 的 target 分数不能超过 baseline 太多

对于匹配到 hard confuser GT 的 query，HERD-HCPR 要求：

```text
它在 target 类别上的分数
不能比 baseline 高太多。
```

设：

```text
p_base_i,t = sigmoid(z_base_i,t)
p_adapt_i,t = sigmoid(z_adapt_i,t)
t in TargetClasses
```

则：

```text
ceiling_i,t = p_base_i,t + slack
```

loss：

```text
L_confuser_anchor_i =
  mean_{t in TargetClasses}
  max(0, p_adapt_i,t - ceiling_i,t)^2
```

当前配置：

```yaml
anchor_confuser_target_slack: 0.008
```

意思是：

```text
如果 baseline 本来没有把 hard confuser 当 target，
HERD-HCPR 也不允许 adapter 把它强行推成 target。
```

---

## 15. 总损失函数

当前 HERD-HCPR 训练的主要损失可以写成：

```text
L =
  lambda_vfl    * L_vfl
  + lambda_role   * L_role
  + lambda_margin * L_priority_margin
  + lambda_hc     * L_high_conf_priority
  + lambda_anchor * L_baseline_anchor
```

在 strict confguard 配置中，权重为：

```yaml
RTDETRCriterionv2:
  weight_dict: {
    loss_vfl: 0.55,
    loss_role: 0.20,
    loss_priority_margin: 0.05,
    loss_high_conf_priority: 0.37,
    loss_baseline_anchor: 0.80,
  }
```

也就是：

```text
L =
  0.55 * L_vfl
  + 0.20 * L_role
  + 0.05 * L_priority_margin
  + 0.37 * L_high_conf_priority
  + 0.80 * L_baseline_anchor
```

每一项的作用：

```text
L_vfl:
  保留 RT-DETRv2 的分类监督形式，
  防止 adapter 偏离正常检测任务。

L_role:
  训练 role head 区分 target / hard_confuser / other / background。

L_priority_margin:
  拉开 target 和 hard confuser 的 logit 间隔。

L_high_conf_priority:
  把可靠 target 推向高置信区间，
  同时压制 hard confuser 的 target 分数。

L_baseline_anchor:
  把 adapter 的修正限制在 baseline 周围，
  防止后期漂移和 AP/Recall 被破坏。
```

---

## 16. 为什么这个方法能提升高置信 recall

假设 baseline 已经输出了一个正确的 NSV 框：

```text
box 和 GT 的 IoU >= 0.50
label = NSV
score = 0.68
```

普通 R50 里它已经算检测到了。

但是如果实际系统只看：

```text
score >= 0.80
```

那它就会被漏掉。

HERD-HCPR 训练时会发现：

```text
这个 query 匹配 target GT；
框质量足够好；
中心也不偏；
但是 target score 还不够高。
```

于是 `L_high_conf_priority` 会推动：

```text
z_NSV 变大
score_NSV 变高
```

但同时：

```text
baseline anchor 限制 z_NSV 不能乱飘；
priority margin 要求 NSV 高于 hard confuser；
confuser guard 要求 hard confuser 不被推成 NSV/NCV；
role head 判断 query 是否像 target。
```

最终效果就是：

```text
正确 target 框:
  更容易进入 score >= 0.70/0.80/0.90

hard confuser:
  不容易被误推成高分 target

bbox 定位:
  基本保持 RT-DETRv2-L baseline 的能力
```

---

## 17. 为什么这不是“把所有 NSV/NCV 分数都加大”

HERD-HCPR 不是这样做：

```text
if label in {NSV, NCV}:
  score = score + 0.2
```

原因有四个。

### 17.1 只对可靠匹配 target 强监督

只有训练时满足：

```text
匹配 target GT
IoU 足够
中心足够近
```

才会被 `L_high_conf_priority` 推向高置信。

错误框、偏移框、背景框不会被当成可靠 target 直接抬分。

### 17.2 hard confuser 有反向约束

如果 GT 是 hard confuser，loss 会压制它的 target 概率：

```text
max(0, p_target - ceiling)^2
```

所以不是所有 target 概率都涨。

### 17.3 baseline anchor 限制修正幅度

adapter 的修正：

```text
Delta = z_adapt - z_base
```

超过信任半径会被惩罚。

### 17.4 bbox 路径被冻结

HERD-HCPR 没有重新训练 bbox head。

因此它不是靠改变框位置、扩大框、放宽定位来制造 recall。

---

## 18. 训练阶段和推理阶段的区别

这是初学者最容易混淆的地方。

### 18.1 训练阶段

训练时有：

```text
图像
GT boxes
GT labels
```

训练会做：

```text
1. 模型前向，得到预测 boxes/logits/roles；
2. Hungarian matcher 把 query 和 GT 匹配；
3. 根据匹配结果计算各种 loss；
4. 反向传播；
5. 只更新 dec_logit_adapter 和 dec_role_head。
```

训练时会使用 GT，所以模型知道哪些预测是：

```text
可靠 target；
hard confuser；
background。
```

### 18.2 推理阶段

推理时没有 GT。

推理只做：

```text
1. 图像前向；
2. 输出 boxes/logits/roles；
3. adapter 修正 logits；
4. sigmoid 得到 scores；
5. role-score fusion；
6. top-k 输出检测框。
```

推理时不会计算：

```text
IoU with GT
L_high_conf_priority
L_baseline_anchor
L_role
```

这些 loss 只在训练时用来塑造 adapter 和 role head。

训练完成后，adapter 和 role head 的参数已经写进 `best.pth`。

所以推理时只需要加载 HERD-HCPR 的 checkpoint。

---

## 19. 一个具体的例子

假设输入一张图像，里面有一个真实 NSV。

### 19.1 baseline 的情况

RT-DETRv2-L baseline 可能输出：

```text
query 37:
  box = [x1, y1, x2, y2]
  label = NSV
  score = 0.69
  IoU with GT = 0.74
```

这个结果在普通 `R@IoU>=0.50` 中已经算命中。

但是在：

```text
score >= 0.80
```

它不算高置信命中。

### 19.2 HERD-HCPR 训练时怎么学

训练时 matcher 把 query 37 匹配到这个 NSV GT。

检查：

```text
label 是 target: yes
IoU >= 0.45: yes
center_l1 <= 0.20: yes
```

所以它是可靠 target。

HERD-HCPR 构造目标分数：

```text
q = max(0.79, sqrt(0.74))
  = max(0.79, 0.86)
  = 0.86
```

如果当前：

```text
score_NSV = 0.69
```

那么 `L_high_conf_priority` 会推动 NSV logit 上升，使 score 更接近 0.86。

同时 baseline anchor 检查：

```text
这次 logit 修正是否超过 trust radius；
是否把 hard confuser 的 target score 推太高；
是否让 target score 低于 baseline。
```

### 19.3 HERD-HCPR 推理时的结果

训练完成后，再输入类似图像，模型可能输出：

```text
query 37:
  box 基本仍由 RT-DETRv2-L 定位路径给出
  baseline score_NSV = 0.69
  adapter delta > 0
  adapted score_NSV = 0.84
  role says: target-like
  final score_NSV = 0.86
```

最后这个框就会进入：

```text
score >= 0.80 的高置信 target 结果集
```

---

## 20. high-confidence recall 是怎么评估的

评估不是简单统计输出了多少高分框。

HERD-HCPR 的高置信 recall 是经过 GT 匹配的。

对阈值 `s`：

```text
R(score >= s, IoU >= 0.50)
  =
  被同类别预测框以 IoU >= 0.50 且 score >= s 检出的 target GT 数量
  /
  target GT 总数量
```

公式写成：

```text
HighConfRecall_s =
  (1 / |G_T|)
  * sum_{g in G_T}
      1[
        exists d in D_T:
          class(d) = class(g)
          IoU(box(d), box(g)) >= 0.50
          score(d) >= s
      ]
```

其中：

```text
G_T:
  target GT 集合

D_T:
  target 预测框集合

s:
  0.70, 0.80, 0.90 等阈值
```

所以：

```text
一个错误高分框不会提高 high-confidence recall；
一个和 GT 不重合的高分框也不会提高 high-confidence recall；
一个类别错了的高分框也不会提高 high-confidence recall。
```

这就是为什么该指标比普通“平均 score 变高”更有意义。

---

## 21. confuser_as_target_rate 是怎么评估的

`confuser_as_target_rate` 用来衡量 hard confuser 被 target 预测框命中的比例。

简化理解：

```text
confuser_as_target_rate
  =
  被 target 预测框覆盖到的 hard confuser GT 数量
  /
  hard confuser GT 总数量
```

公式：

```text
ConfuserAsTargetRate =
  (1 / |G_C|)
  * sum_{g in G_C}
      1[
        exists d in D_T:
          IoU(box(d), box(g)) >= tau_conf
      ]
```

其中：

```text
G_C:
  hard confuser GT 集合

D_T:
  target 预测框集合

tau_conf:
  混淆统计使用的 IoU 阈值，当前配置 metric_confusion_iou = 0.3
```

这个指标越低越好。

HERD-HCPR 的目标是：

```text
high-confidence target recall 上升；
confuser_as_target_rate 下降或至少不升。
```

---

## 22. guarded_high_conf_strict_score 为什么用于选 checkpoint

如果只按 `score >= 0.90` recall 选 checkpoint，可能会选到危险模型：

```text
高置信 recall 好看；
但 AP50-95 下降；
R50-95 下降；
hard confuser 误判上升。
```

所以 HERD-HCPR 使用更严格的综合指标。

代码中的核心思想是：

```text
奖励:
  score50/60/70/80/90 的 target high-conf recall；
  target AP50/AP50-95 不下降；
  target Recall50/Recall50-95 不下降。

惩罚:
  AP 或 Recall 掉到 baseline 以下；
  confuser_as_target_rate；
  高置信 confuser_as_target_rate。
```

简化表达：

```text
StrictScore =
  HighConfBandScore
  + positive AP/Recall terms
  - AP/Recall drop penalties
  - confuser penalties
```

更接近实现的写法是：

```text
HighConfBand =
  0.10 * R50
  + 0.15 * R60
  + 0.30 * R70
  + 0.30 * R80
  + 0.15 * R90
```

其中：

```text
R50 = target_high_conf_recall_iou50_score50
R60 = target_high_conf_recall_iou50_score60
R70 = target_high_conf_recall_iou50_score70
R80 = target_high_conf_recall_iou50_score80
R90 = target_high_conf_recall_iou50_score90
```

然后：

```text
GuardPenalty =
  max(0, -Delta_AP50)
  + max(0, -Delta_AP50_95)
  + max(0, -Delta_R50)
  + max(0, -Delta_R50_95)
```

严格惩罚项：

```text
StrictAPPenalty =
  10 * max(0, -Delta_AP50_95)
  + 4  * max(0, -Delta_AP50)
  + 16 * max(0, -Delta_R50_95)
  + 24 * max(0, -Delta_R50)
```

最终 strict score 可以理解为：

```text
guarded_high_conf_strict_score =
  guarded_high_conf_band_score
  - StrictAPPenalty
```

所以它不是单纯追求高分 recall，而是在问：

```text
这个 checkpoint 是否真的比 baseline 更可靠？
```

---

## 23. 150 epoch 结果说明了什么

你的 150 epoch 长训结果说明：

```text
HERD-HCPR 的高置信提升不是短期偶然波动。
```

E150 best epoch111 相对 RT-DETRv2-L baseline：

```text
target_AP50-95_delta              +0.000704
target_Recall50_AR100_delta       +0.000000
target_Recall50-95_AR100_delta    +0.000818
score>=0.70 high-conf recall      +0.058628
score>=0.80 high-conf recall      +0.092920
score>=0.90 high-conf recall      +0.264381
confuser_as_target_rate           -0.021254
guarded_high_conf_strict_score    +0.102774
```

最后一轮 epoch149 也仍然保持正向：

```text
target_AP50-95_delta              +0.000756
target_Recall50_AR100_delta       +0.000000
target_Recall50-95_AR100_delta    +0.000818
score>=0.70 high-conf recall      +0.057522
score>=0.80 high-conf recall      +0.090708
score>=0.90 high-conf recall      +0.262168
```

这说明：

```text
R50 长期守住；
R50-95 没有被破坏；
AP50-95 没有被破坏；
score>=0.90 的 target recall 大幅提升；
hard confuser 误判比例下降；
baseline anchor 抑制了后期漂移。
```

---

## 24. Ablation 告诉我们每个模块的作用

ablation 结果可以解释为：

```text
dec_logit_adapter:
  真正执行 target-aware logit 校准。
  没有它，只靠 role head 不够。

L_high_conf_priority:
  直接推动可靠 target 进入高置信区间。

role head / role fusion:
  帮助 query 区分 target 和 hard confuser，
  对 score>=0.90 特别关键。

confuser guard:
  防止 hard confuser 被推成 target。

baseline anchor:
  主要贡献是稳定性，
  防止训练后期 adapter 漂移。

guarded_high_conf_strict_score:
  确保选到的 checkpoint 不是只会抬分，
  而是 AP/Recall/混淆都受控的模型。
```

尤其是 baseline anchor 的结论很重要：

```text
no_baseline_anchor:
  best strict delta  +0.095891
  last strict delta  +0.032008

full HCPR:
  best strict delta  +0.096263
  last strict delta  +0.096263
```

这说明：

```text
baseline anchor 不一定让峰值高很多，
但它能让好结果稳定留到训练后期。
```

---

## 25. 最终可以怎样向别人解释这个方法

如果要用一句论文式的话解释：

```text
HERD-HCPR freezes a strong RT-DETRv2-L detector and learns a lightweight
role-aware logit adapter under a baseline-anchored trust region, so that
reliable detections of user-specified heritage target classes are promoted
into high-confidence score bands while hard confusers are discouraged from
receiving high target scores.
```

中文可以写成：

```text
HERD-HCPR 冻结强 RT-DETRv2-L 检测器，只训练轻量级 role-aware logit adapter，
并通过 baseline-anchored trust region 限制校准幅度。
该方法将已经定位正确的用户指定目标遗产检测框推入高置信区间，
同时抑制 hard confuser 获得高 target score，
从而在基本保持原有定位质量的前提下提升高置信目标召回。
```

如果要用小白版解释：

```text
RT-DETRv2-L 已经很会找框了，所以 HERD-HCPR 不再大改它。
HERD-HCPR 只在分类分数旁边加了一个小校准器：
看到像 NSV/NCV 且框已经对的结果，就把它更稳地推到高分；
看到像 NBV/MG/TG/WV/SB/WB 的混淆目标，就不要让它冒充高分 NSV/NCV。
为了不乱改，还让校准器始终贴着原 baseline 的判断走。
```

---

## 26. 从图像到高置信框的最终伪代码

下面是推理阶段的伪代码。

```python
def infer_one_image(image, model, threshold=0.80):
    # 1. preprocess
    x = preprocess(image)  # resize, normalize, to tensor

    # 2. RT-DETRv2-L backbone + encoder
    features = model.backbone(x)
    memory = model.encoder(features)

    # 3. decoder queries
    query_features = model.decoder_layers(memory)

    detections = []
    for h_i in query_features:
        # 4. baseline RT-DETRv2-L outputs
        box_i = bbox_head(h_i)
        z_base_i = class_head(h_i)

        # 5. HERD-HCPR role and adapter
        r_i = role_head(h_i)
        delta_i = logit_adapter(h_i, r_i)

        # 6. adapted logits
        z_i = z_base_i + delta_i

        # 7. class scores
        scores_i = sigmoid(z_i)

        # 8. role-score fusion
        role_prob_i = softmax(r_i)
        scores_i = apply_role_score_fusion(scores_i, role_prob_i)

        # 9. collect class predictions
        for class_id, score in enumerate(scores_i):
            detections.append((box_i, class_id, score))

    # 10. top-k selection and coordinate restore
    detections = topk(detections)
    detections = restore_boxes_to_original_pixels(detections, image.size)

    # 11. high-confidence target filtering
    target_ids = {NSV_ID, NCV_ID}
    high_conf_targets = [
        det for det in detections
        if det.class_id in target_ids and det.score >= threshold
    ]

    return high_conf_targets
```

实际代码比这个复杂，因为有多层 decoder、batched inference、坐标格式转换、top-k flatten 等细节。但核心逻辑就是上面这些。

---

## 27. 训练阶段的最终伪代码

下面是训练 HERD-HCPR 第二阶段的伪代码。

```python
def train_hcpr_stage(model, baseline_checkpoint, dataloader):
    # 1. load RT-DETRv2-L baseline
    model.load_state_dict(baseline_checkpoint)

    # 2. freeze detector
    for name, param in model.named_parameters():
        param.requires_grad = False

    # 3. only adapter and role head are trainable
    for name, param in model.named_parameters():
        if name.startswith("decoder.dec_logit_adapter"):
            param.requires_grad = True
        if name.startswith("decoder.dec_role_head"):
            param.requires_grad = True

    for images, targets in dataloader:
        outputs = model(images, targets=targets)

        # outputs include:
        #   pred_boxes
        #   pred_logits
        #   pred_base_logits
        #   pred_logit_deltas
        #   pred_roles

        # 4. match predictions with GT
        indices = hungarian_match(outputs, targets)

        # 5. standard detection classification supervision
        loss_vfl = compute_vfl(outputs, targets, indices)

        # 6. role supervision
        loss_role = compute_role_loss(outputs, targets, indices)

        # 7. target/confuser margin
        loss_margin = compute_priority_margin(outputs, targets, indices)

        # 8. high-confidence target promotion and confuser suppression
        loss_hc = compute_high_conf_priority(outputs, targets, indices)

        # 9. baseline-anchored trust region
        loss_anchor = compute_baseline_anchor(outputs, targets, indices)

        # 10. total loss
        loss = (
            0.55 * loss_vfl
            + 0.20 * loss_role
            + 0.05 * loss_margin
            + 0.37 * loss_hc
            + 0.80 * loss_anchor
        )

        # 11. update only adapter and role head
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
```

---

## 28. 最后再用一条线串起来

一张图像进来时：

```text
1. RT-DETRv2-L 先用 backbone/encoder/decoder 找出候选 query。
2. 每个 query 产生一个 box 和 baseline class logits。
3. HERD role head 判断这个 query 像 target、hard confuser、other 还是 background。
4. HERD logit adapter 根据 query 特征和 role 信息产生一个小的 logit 修正。
5. 最终 logits = baseline logits + 小修正。
6. sigmoid 得到分类 score。
7. postprocessor 根据 role 信息轻量修正 score。
8. top-k 输出检测框。
9. 过滤 label 属于 NSV/NCV 且 score >= 0.70/0.80/0.90 的结果。
```

训练时：

```text
1. baseline 已经很强，所以冻结主检测器。
2. 只训练 adapter 和 role head。
3. 对可靠 target，推动它进入高置信区间。
4. 对 hard confuser，压制它的 target 高分。
5. 用 baseline anchor 限制 adapter 不要偏离 baseline 太远。
6. 用 strict score 选择真正守住 AP/Recall 且提升高置信 recall 的 checkpoint。
```

这就是 HERD-HCPR 为什么能够做到：

```text
普通 R50 基本不变；
target AP50-95 基本不掉；
score>=0.70/0.80/0.90 的 target recall 明显提升；
hard confuser 被误判为 target 的比例下降。
```

