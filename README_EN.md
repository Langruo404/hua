# 花兒 · Hua

> 窗前那一句，是一句鄉。
> — S5 · 1024

**Vocabulary Expansion for a Sub-Million-Parameter Chinese Poetry Language Model**

[中文](README.md) · [Full report](REPORT_EN.md) · [中文报告](REPORT.md) · [Ratings](evaluation/ratings.csv) · [Results](evaluation/results.json)

On Christmas Eve 2026, the experiment began with three new Chinese characters. By Christmas Day, the vocabulary had grown by 640.

Hua is an independent study of vocabulary expansion for Daughter, the character-level poetry model in [OpenAI’s report](https://openai.com/index/surprising-agent-behavior-in-eim1/). Try the [original sampler](https://cdn.openai.com/ctf-cdn/daughter-poetry-sampler/ee89db84-2c67-4b71-8e74-06f09fb077b5/index.html) or [compare outputs](REPORT_EN.md#matched-examples). Expanded checkpoints are offline.

## Training routes

The model uses two causal attention blocks, a hidden width of 128, a 128-position context and a copy mechanism. The sampler reports 491,520 trainable parameters. Including fixed tables, storage grew from 638,976 to 966,656 scalars.

```mermaid
flowchart TD
    O["Original · 384"] --> P["S1 · 387 · probe"]
    O --> A["S2 · 416 · C1225"]
    A --> B["S3 · 512 · B1225"]
    B --> C["S4 · 768 · C1225"]
    C --> X["S5 A · 1024"]
    B ==>|add 512 characters| Y["S5 B · 1024 · B1224 selected"]
    O --> Z["S5 C · 1024"]
```

S5 compared three starting checkpoints. The selected 1024 model inherited the 512 weights directly. All four 768 trials failed the naturalness criterion. In a separate ablation, teacher supervision reduced drift on existing characters, while penalizing unseen pairs increased loss on genuine unseen combinations.

## Blinded evaluation

Three AI judges from the same model family independently rated 800 poems across 200 matched groups. Each group shared a prompt and seed. All outputs were retained.

|Vocabulary|Severe error|Naturalness|Poetic quality|Inventiveness|Style|Save|High-rated|First choice|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|384|9.2%|3.295|2.553|2.213|3.952|2.0%|0.8%|15.3%|
|512|19.0%|2.560|2.850|3.135|3.777|11.0%|10.8%|29.7%|
|768|37.8%|2.325|2.578|3.125|3.475|7.5%|8.0%|23.0%|
|1024|30.5%|2.572|2.827|3.303|3.623|15.3%|15.3%|32.0%|

High-rated poems scored at least 4/5 for both poetic quality and inventiveness and 3/5 for naturalness. The 1024 model received 192 votes versus 178 for 512. The paired 95% bootstrap interval for the difference spans −7.17 to +11.67 percentage points. The severe error rate rose by 11.5 points. Differences in data, budgets and starting checkpoints prevent attributing these outcomes to vocabulary alone. Human preferences remain untested.

## Reproduce the statistics

With Python 3.11+ from the repository root, run the following commands to check means, majority errors and 48 paired intervals.

~~~bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python evaluation/verify.py
~~~

Run `python3 experiments/verify.py` with the standard library to check selection, ablation results and stage reviews from [47 archived runs](experiments/README.md).

## Local CPU examples

After the statistics setup above, install the package and run the synthetic examples without private inputs. Use a fresh output directory for the corpus.

~~~bash
.venv/bin/python -m pip install .
.venv/bin/python -m unittest discover -s tests
.venv/bin/python examples/expand_vocab.py
.venv/bin/python corpus/prepare.py corpus/toy.json toy-output
~~~

The repository includes [both FP32 checkpoints](models/README.md) and [historical texts](corpus/README.md). After installation, generate locally and replay the 400 final continuations without downloading models.

~~~bash
.venv/bin/python examples/generate.py models/Hua-512 --prompt 花兒
.venv/bin/python examples/generate.py models/Hua-1024 --prompt 花兒
.venv/bin/python experiments/verify.py --review corpus/history
.venv/bin/python experiments/check_models.py corpus/history models
.venv/bin/python examples/compare.py
~~~

Hua.from_pretrained takes a directory with model.safetensors and vocab.json, or a trusted .pt path and an explicit vocabulary path. generate returns the suffix only. Unknown characters raise an error. No remote lookup or full historical training pipeline is included. [Model checks](models/README.md) · [Experiment index](experiments/README.md)

## Credits and licensing

Thanks to OpenAI for the original sampler and report. Codex assisted with implementation and evaluation. Codex subagents generated the additional training poems. The [MIT License](LICENSE) covers original code contributions only. Weights, vocabularies, corpora, ratings, reports, poems and upstream materials are outside its scope. Redistribution rights for upstream model materials remain unconfirmed. No model or dataset license is granted. See [provenance and scope](THIRD_PARTY.md).

---

圣诞快乐，花儿。
