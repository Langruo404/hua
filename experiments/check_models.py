"""Recompute validation NLL only. Never evaluate confirmation/test splits here."""

import argparse
import json
from pathlib import Path

import torch

from hua import Hua
from hua.training import evaluate

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("review", type=Path)
    p.add_argument("models", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    source = Path(__file__).parent / "numeric/runs.jsonl"
    runs = {r["run"]: r for r in map(json.loads, source.read_text().splitlines())}
    for n, name, epoch, old in [(512, "s3/B1225", 19, 416), (1024, "s5/B1224", 6, 512)]:
        model = Hua.from_pretrained(args.models / f"Hua-{n}")
        run = runs[name]
        texts = [
            json.loads(line)["text"]
            for line in (args.review / (run["data"] + "-val.jsonl"))
            .read_text()
            .splitlines()
        ]
        val = evaluate(model.weights, model.vocab, texts, old)
        errors = []
        for band, expected in run["history"][epoch]["val"].items():
            actual = val[band]
            if actual["n"] != expected["n"]:
                raise ValueError((n, band))
            if actual["n"]:
                errors.append(abs(actual["nll"] - expected["nll"]))
        print(n, val["all"], "maximum NLL difference", max(errors))
        if not all(e < 1e-5 for e in errors):
            raise ValueError(n)
