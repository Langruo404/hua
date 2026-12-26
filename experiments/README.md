# 实验索引

[参数摘要](../configs/stages.json)记录历史选择，未作为训练入口。表中路径相对只读档案。完整数据见[报告](../REPORT.md#阶段实验)。

|阶段|起点与预算|选择与失败|归档证据|
|---|---|---|---|
|S1|原版加三字，十六行，60 步|只更新新输入输出向量。两条条件概率探针无法证明泛化|train.py、check.js、results.txt|
|S2|从原版重启，120 首，最多 30 轮，耐心 3|A 新向量、B 加偏置、C 加旧网络、D 重置可训练矩阵。三种子验证总 NLL 均值选 C，取中位 C1225。D 新字较好但旧字损失高|s2/TRAINING.md、train2.executed.py、selection.json。train2.py 后补导出 detach，仅重跑选择|
|S3|C1225 加 96 字，1155 首，同上限|A 冻结，B 第二轮解冻。总损失选 B1225 第 19 轮，新字验证损失从第 8 轮 5.081 回升到 5.355|s3/DATA.md、TRAINING.md、exp/runs/B1225/history.jsonl|
|S4|各从 B1225 加 256 字，各 12 轮|A 长诗偏多，B 补短诗和加权，C 提学习率，D 加教师和搭配惩罚。四次自然度双降，保留 512。教师减缓旧分布漂移，惩罚损害真实未见搭配。替换 48 首保持总字数，6 轮后两人均判低于 C|s4/README.md、engine/adapt.py、d14/REPORT.md、ab14/REPORT.md、dev15/STATUS.md、blind200/STATUS.md|
|S5|3587 首，A 从 C768、B 从 B512、C 从原版。预算 2444580 个目标，A 扣 1426800，实际继承 713400，整首停训余 81|1225 初筛 B，复核 1224 和 1226，合格三种子按新增 NLL 取中位 B1224 第 6 轮。自然度一平一升|s5/winter/protocol.md、run.py、REPORT.md、B1224/config.json|

S4 C 与 S5 的选轮先要求全旧诗 NLL ≤ 512 基准的 1.10 倍，各新增段优于未训练基线，再按新增、全部 NLL 和轮次升序。确认集不参与选轮。阶段 20 对、S4 扩样 200 对和终评 200 组分开统计，见[方法](../METHODS.md)。终评依据 s5/finale/PLAN.md、sample4.py、analyze.py 与 REPORT.md，保留首次续写。

## 复用范围

训练模块实现 S4 C 和 S5 的基础目标。训练步骤由调用者组织，第二轮前调用 unfreeze。S3 可将两种权重均设为 1，采用对应学习率并按总 NLL 选轮。合成例子只演示两步。未移植历次调度、教师消融或盲评流程。

corpus/prepare.py 适用于小样本，沿用输入划分，去标点和空白后双向匹配，相似度至少 0.65 或连续重合 16 字即停下供审阅。只统计训练集，邻字保留标点。目标为 30 次、10 首、左右各 8 种。未对历史全库重建或人工审稿。

## 从记录复核研究过程

在核心仓库运行 `python3 experiments/verify.py`，只需 Python 标准库。脚本检查摘要、分段损失、S2/S3 分组选种、S5 验证门槛与中位种子、S4 四轮自然度否决、换稿结果和扩样票数。完整终评另运行 `python3 evaluation/verify.py`。

|文件|单位与用途|
|---|---|
|[probes](numeric/probes.jsonl)|S1 每 10 步记录一次损失和两个指定目标的条件概率，含起点|
|[runs](numeric/runs.jsonl)|47 个运行的配置摘录及 552 条记录，含第 0 轮、未训练基线、试跑、消融和换稿。train_online 是在线损失，val 为未加权验证统计，grad_norm 是逐步裁剪前范数，后期只记最大值|
|[ablation](numeric/ablation.jsonl)|D14 第六轮的 C、T、U、D。每项为计数和值，tv 是旧字条件分布偏移，novel 是未见搭配损失。保留归档日志精度|
|[sampling](numeric/sampling.jsonl)|39 个千条采样池。repeat、empty、truncated、hits 分别统计续写复读、空诗、截断及历史重合标记，比较范围随阶段变化|
|[stage-ratings](numeric/stage-ratings.jsonl)|1,840 条匿名单诗判断。按 stage、reader、pair 分组。sample_index 从 0 开始，对应完整采样池。未询问的字段为空。S3 按四项总分计胜，不能当作直接偏好|

S2/S3 采用当轮运行名。S4 A–D 中 512 对应 B1225，768 对应 candidate。blind200 的 B/C 为 S4 C 轮的 512/768。swap 的 B/C/E 为 512、768 C 和换稿版。S5 的 B/C 为 512 和入选 1024。终评按 group（从 1 开始）和 vocab 关联 evaluation/ratings.csv，独立于以上批次。

## 依赖私有档案的步骤

以下命令在仓库根目录运行，输出目录须不存在。extract.py 只读取指定的可信档案，逐运行比对 train 和 val 的原文件摘要。review 为保留原文的提取目录。仓库收录经核对的文本文件，未收录私有筛查规则。可额外传入 --exclude-pattern 和本地正则文件路径生成删行副本 screened。该副本不能替代完整复算输入。

~~~bash
python3 experiments/extract.py ../hua-spring ../hua-review-new
python3 experiments/verify.py --review ../hua-review-new/review
.venv/bin/python experiments/check_models.py ../hua-review-new/review ../hua-model-candidates
~~~

仓库中的 [corpus/history](../corpus/README.md) 与提取的 review 副本均保留 27 个切分文件、39 个采样池、120 条消融开发文本和 800 条终评续写。训练行跨阶段复用，不能相加当作独立诗作数。S4 E 的 48 处替换可按 C/E 相同行号比对。历史 test 已用于评估或留作历史记录，不宜再用于独立验收。文本目录未收录私人修订记录、会话或上游训练文本。两版模型另见 [models](../models/README.md)。

本地用 512 第 19 轮和 1024 第 6 轮导出包复算 3,214 和 11,089 个验证目标，各分段 NLL 最大绝对差分别为 2.09e-10 以内和 0。此检查只用验证集，未重训。
