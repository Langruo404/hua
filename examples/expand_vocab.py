"""Two tiny CPU updates on artificial data, no archive required."""

import json
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

from hua import Hua
from hua.expansion import Expansion
from hua.model import shapes
from hua.training import evaluate, select, step
from hua.vocabulary import Vocabulary


def tiny():
    vocab = Vocabulary(list("~＊ ䷀\n甲乙丙"))
    rng = torch.Generator().manual_seed(7)
    return Hua(
        {
            k: torch.randn(shape, generator=rng) * 0.01
            for k, shape in shapes(len(vocab.tokens)).items()
        },
        vocab,
    )


def main():
    torch.set_num_threads(1)
    base = tiny()
    exp = Expansion(base, "丁戊")
    opt = exp.optimizer()
    val = ["甲乙甲", "乙丁甲戊"]

    def metrics():
        return evaluate(exp.merged(), exp.vocab, val, 8, 9)

    baseline = metrics()
    history = {}
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        (folder / "vocab.json").write_text(json.dumps(exp.vocab.tokens))
        for epoch in (1, 2):
            if epoch == 2:
                exp.unfreeze(opt)
            loss, norm = step(exp, opt, ["甲乙丁戊甲", "乙丙丁" * 14])
            history[epoch] = metrics()
            print(epoch, loss, norm, history[epoch])
            save_file(exp.merged(), folder / f"{epoch}.safetensors")
        ref = evaluate(base.weights, base.vocab, val[:1], 8)["all"]["nll"]
        best = select(history, baseline, ref)
        print("eligible epoch", best)
        if best is not None:
            restored = Hua.from_pretrained(folder / f"{best}.safetensors")
            if evaluate(restored.weights, restored.vocab, val, 8, 9) != history[best]:
                raise RuntimeError("reload mismatch")


if __name__ == "__main__":
    main()
