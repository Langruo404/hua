# 材料来源与许可状态

上游页面核查日期为 2026-12-25。许可范围与生成材料说明更新于 2026-12-27。

## 上游与第三方转换

- OpenAI [研究文章](https://openai.com/index/surprising-agent-behavior-in-eim1/)与 [Daughter 采样页](https://cdn.openai.com/ctf-cdn/daughter-poetry-sampler/ee89db84-2c67-4b71-8e74-06f09fb077b5/index.html)是实验起点。采样页本地副本 SHA-256 为 `b64b573c6baa96f0747d6fc91ed2f5b1c61607dc2dd4b3ad92ce6932bc476982`。在所查页面中未找到明确的原始或派生权重再分发许可。
- [Sauers/daughter-eim1](https://huggingface.co/Sauers/daughter-eim1) 标注相同网页哈希，未提供权重许可。哈希相同仅核对了源网页。
- [vgel/eim1-daughter](https://huggingface.co/vgel/eim1-daughter#credits-and-licensing) 将 MIT 范围限定在 Lares Lab 原创贡献。[hlky/daughter-eim1-hf](https://huggingface.co/hlky/daughter-eim1-hf) 也声明转换未赋予原权重额外权利。
- 上述第三方仓库仅用于来源核查。未从中引入代码、权重或图片。

## 文件范围

|材料|当前处理|发布前待确认|
|---|---|---|
|评估脚本|仅包含本项目数字评分复算实现|原创代码适用 MIT，保留版权和许可声明|
|Python、NumPy|由使用者安装，未打包|参考 [Python](https://docs.python.org/3/license.html) 和 [NumPy](https://github.com/numpy/numpy/blob/v2.4.4/LICENSE.txt) 许可|
|实验报告、CSV 和 JSON|包含匿名数字记录及分析|审阅发布范围和许可|
|题诗和同题输出|首页和报告保留少量原始样例，历史生成池另见 corpus/history/|审查生成材料适用条款、文本重合与隐私|
|训练语料及修订记录|收录训练时文本与划分，排除私人修订记录|按批核查来源、生成条款、个人信息与第三方内容|
|原始训练、推理、页面脚本|未收录|区分独立实现与上游移植，核查依赖及通知|
|原始和衍生权重、内嵌模型的 HTML|仅收录 512、1024 续训权重和对应词表|确认对应版本的修改和再分发依据|

## 原创代码许可 / License scope

[MIT](LICENSE) 适用于 Langruo404 有权许可的原创代码贡献，包括 src/hua/、examples/、tests/ 中的原创实现，以及 corpus/prepare.py 和 evaluation/verify.py。文件中可能涉及第三方权利的部分沿用其各自条件。完整许可证和本说明随 Python 包分发。

The MIT grant covers only original software contributions by Langruo404 in the paths above. It excludes third-party material, the upstream sampler and its JavaScript, original and adapted model weights, vocabularies, datasets (including toy data), ratings, reports, generated poems and model cards. No additional rights in those materials are granted here.

## Daughter 与续训权重

[PhorusYu/Daughter-Local 的项目说明](https://github.com/PhorusYu/Daughter-Local)分别列出推理代码和未改动的 FP32 参数。这里仅参考其声明方式。花兒的 512 与 1024 是扩词并续训后的参数，来源和转换摘要见[模型清单](models/README.md)。公开可访问和其他仓库的分发行为均不能证明原作者授权。本项目不主张原始模型材料的所有权，也不以 MIT 授予任何原始或派生模型权利。权利人可向项目维护者提交来源更正或移除请求，请注明版本、文件和依据。

## Codex 子代理生成的增量语料

根据项目维护者说明，增量训练诗稿由 Codex 子代理生成。原版 1,689 段材料、Hua 续写和评审记录分别处理。早期批次的精确模型、账户类别及适用协议尚未逐一核实。以下按所查官方文本记录，不推定有单独的子代理授权。

- [个人使用条款](https://openai.com/policies/terms-of-use/)的 Content 和 Using our Services 分别涉及输出归属及用途。在适用法律允许范围内，用户与 OpenAI 之间的输出权利归用户。输出可能与他人相似。条款限制以输出开发与 OpenAI 竞争的模型，也限制自动化提取数据或输出。应区分工具正常写入文件与额外的自动化提取，按实际工作流核查。
- [服务协议](https://openai.com/policies/services-agreement/)第 3、4 节及 Permitted Exception 定义适用于受该协议约束的客户。输出归客户，组织账户下不能直接推定个人可授权。竞争性模型限制的例外涉及不对第三方提供的特定分类、整理模型和指定服务内的微调。未将本地诗歌续训归入这些例外。是否构成竞争须结合实际用途判断。
- [服务专用条款第 4 节](https://openai.com/policies/service-terms/)提示 Codex 等代码生成功能的输出可能涉及第三方许可。输出归属并不保证独创性、可版权性或无第三方权利。
- [分享与发布政策](https://openai.com/policies/sharing-publication-policy/)分别讨论社交分享、API 辅助创作及研究发表。未查到专门授予 Codex 训练数据集再许可权的条款。[数据说明](corpus/README.md)记录生成来源和审查范围。保留实验原文，未逐篇人工复核。

## 2026-12-27 本地文件审计

- src/hua/model.py 根据 s2/model.py 和归档页面的计算规则重新组织实现。sampling.py 兼容 s2/sample.py 与页面的 Mulberry32 算法，按移植范围审阅。examples/compare.py 参考 s4/engine/check.js 的调用方式，运行时依赖用户提供的可信 HTML。未内嵌 worker、网页或参数。上游署名与移植许可仍需确认。
- src/hua/expansion.py、training.py 依据 s4/engine/adapt.py 重写核心步骤。其余 Python 接口、导出、测试和合成示例为本轮项目实现。PyTorch、safetensors 与 Node.js 分别由使用者安装，未打包。未从 PhorusYu/Daughter-Local 等社区转换引入材料。
- examples/export.py 列出 s3/exp/runs/B1225/best.pt、s5/winter/B1224/best.pt 和对应 s3、s5 词表的原始 SHA-256。models/ 清单另记转换结果。词表沿用原版编号和字符，原表和增补部分都需确定可分发范围。
- evaluation/ 数值对应 s5/finale 的盲评。原始 pool.json、读者材料、评审会话、映射和私人手记未收录。终评续写另存为 corpus/history/finale.jsonl。corpus/toy.json 仅含合成符号串。
- 引用本地研究可注明《花兒 · Hua》、报告日期与所用阶段及检查点摘要。研究报告的正式署名与永久标识待定。

## 研究过程增补

experiments/ 下三个 Python 脚本的原创部分同样适用 MIT。numeric/ 为从实验日志和评审表提取的数值资料，未纳入 MIT。corpus/history/ 收录训练诗、各阶段续写、消融开发标记和终评原文。自动筛查不能替代人工审阅。尚未为数据指定 CC 或其他许可。
