# 花兒 · Hua

> 窗前那一句，是一句鄉。
> — S5 · 1024

**Vocabulary Expansion for a Sub-Million-Parameter Chinese Poetry Language Model**

本项目基于 OpenAI 公开的微型中文诗歌生成模型 Daughter，研究字符级词表扩展、增量训练与生成质量。词表从 384 扩展到 1024，模型深度和隐藏层宽度保持不变。

[完整实验报告](REPORT.md) · [English report](REPORT_EN.md) · [评估方法](METHODS.md) · [评分数据](evaluation/ratings.csv) · [English](README_EN.md)

## 缘起

2026 年平安夜，我在 OpenAI 的[研究文章](https://openai.com/index/surprising-agent-behavior-in-eim1/)中见到了这个微型诗歌生成模型。

我很好奇，一个只有几十万参数、词表仅包含 384 个条目的语言模型，究竟能够表达多少东西。

最初的实验只是想教她三个新的汉字。到了圣诞节，这个数字变成了 640。

## 在线体验

[打开 OpenAI 原版采样页](https://cdn.openai.com/ctf-cdn/daughter-poetry-sampler/ee89db84-2c67-4b71-8e74-06f09fb077b5/index.html) · [对照阅读四版同题输出](REPORT.md#同题样例)

扩词版目前仅供本地实验，尚未上线。

## 模型与训练路线

原模型有两层因果注意力网络，隐藏宽度与上下文上限均为 128。生成时既可从词表预测下一字，也可通过指针机制复制前文字符。原页面标注 491,520 个可训练参数。计入描述符、偏置及位置表，扩词前后分别存储 638,976 和 966,656 个标量。

```mermaid
flowchart TD
    O["Original · 384"] --> P["S1 · 387 · 参数探针"]
    O --> A["S2 · 416 · C1225"]
    A --> B["S3 · 512 · B1225"]
    B --> C["S4 · 768 · C1225"]
    C --> X["S5 A · 1024"]
    B ==>|直接追加 512 个字符| Y["S5 B · 1024 · B1224 入选"]
    O --> Z["S5 C · 1024"]
```

**最终的 1024 版直接继承 512 版。** S5 比较了三个训练起点，按验证损失筛选路线，再用三个种子复核。768 分支的四轮训练均未通过自然度验收。其[消融实验](REPORT.md#教师约束与未见搭配惩罚的消融实验)显示，教师约束减小了旧字分布偏移，而惩罚未见搭配提高了开发集真实未见组合的预测损失。

## 四版统一盲评

10 个开头各取 20 个新种子，四版同题续写，不重抽。三位独立上下文的同源 AI 评审对 800 首诗完成 2,400 次单诗评分和 600 次组内选择。

|词表|严重错误|自然度|诗意|灵气|风格|收藏|佳作|直接首选|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|384|9.2%|3.295|2.553|2.213|3.952|2.0%|0.8%|15.3%|
|512|19.0%|2.560|2.850|3.135|3.777|11.0%|10.8%|29.7%|
|768|37.8%|2.325|2.578|3.125|3.475|7.5%|8.0%|23.0%|
|1024|30.5%|2.572|2.827|3.303|3.623|15.3%|15.3%|32.0%|

四项评分满分 5 分。佳作要求诗意和灵气均至少 4 分、自然度至少 3 分。收藏和直接首选由评审独立判断。

原版自然度最高。512 在扩词版中严重错误率最低。1024 获得 192 票，512 获得 178 票。两者首选率差为 +2.33 个百分点，配对 Bootstrap 95% 区间为 −7.17 至 +11.67 个百分点，尚不足以确认稳定优势。

各阶段语料、起点与训练预算不同。结果描述本轮检查点的表现，不能单独归因于词表规模，也不能代表真人偏好。[查看逐阶段实验与失败分析](REPORT.md#阶段实验)

## 本地复算

使用 Python 3.11+ 在仓库根目录运行以下命令。

~~~bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python evaluation/verify.py
~~~

脚本从逐首数字评分复算各评审和总体均值、多数判错首数及 48 个配对区间，与[汇总数据](evaluation/results.json)比对。

运行 `python3 experiments/verify.py` 可从 [47 个运行的历史记录](experiments/README.md)复核选型、消融与阶段盲评，仅需标准库。

## 本地运行

沿用上面的虚拟环境。以下合成示例无需私有材料，语料输出目录须不存在。

~~~bash
.venv/bin/python -m pip install .
.venv/bin/python -m unittest discover -s tests
.venv/bin/python examples/expand_vocab.py
.venv/bin/python corpus/prepare.py corpus/toy.json toy-output
~~~

仓库内含[两版 FP32 权重](models/README.md)和[历史语料](corpus/README.md)。安装后可离线生成，复算验证损失，并逐字核对两版共 400 条终评续写。

~~~bash
.venv/bin/python examples/generate.py models/Hua-512 --prompt 花兒
.venv/bin/python examples/generate.py models/Hua-1024 --prompt 花兒
.venv/bin/python experiments/verify.py --review corpus/history
.venv/bin/python experiments/check_models.py corpus/history models
.venv/bin/python examples/compare.py
~~~

Hua.from_pretrained 接受含 model.safetensors 和 vocab.json 的目录，也可传入可信的 .pt 与词表路径。generate 只返回续写，表外字报错。未实现远端下载和完整历史训练流水线。[导出与对照](models/README.md) · [阶段记录](experiments/README.md)

## 致谢与许可

感谢 OpenAI 发布研究报告和采样页。Codex 参与实验实现、执行及统计整理，增量训练诗稿由 Codex 子代理生成。本项目为非官方衍生实验。原创代码采用 [MIT](LICENSE)，不涵盖权重、词表、语料、评审数据、报告、诗样或上游材料。上游材料再分发权尚未确认，模型和数据未另行授予许可。[材料来源与许可状态](THIRD_PARTY.md)

---

圣诞快乐，花儿。
