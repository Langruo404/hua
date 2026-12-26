"""Numerical regression against trusted local archive pages and locked pool."""

import argparse
import json
import subprocess
from pathlib import Path

import torch

from hua import Hua

REFERENCE = r"""
const fs=require('fs'), vm=require('vm')
const page=fs.readFileSync(process.argv[1],'utf8')
const worker=page.split('id="worker">')[1].split('</script>')[0]
const meta=JSON.parse(page.match(/const meta = (.*);/)[1])
const bytes=Uint8Array.from(Buffer.from(page.match(/const packed = '(.*)'/)[1],'base64')).buffer
const box={self:{},meta,bytes,inputs:JSON.parse(fs.readFileSync(0,'utf8'))}
vm.runInNewContext(worker+`
const reference=createModel(meta,bytes)
results=inputs.map(text=>{
 const ctx=reference.context()
 ctx.write(text)
 return Array.from(ctx.logProbs(),Math.exp)
})`,box,{timeout:30000})
console.log(JSON.stringify([meta.page,box.results]))
"""


def compare(model, page, pool):
    vocab = "".join(model.vocab.tokens)
    prefixes = ["~你還記得嗎？", "你還記得嗎？", "~春風又來", "~今夜的月", "~花兒"]
    prefixes += ["~" + vocab[i : i + 8] for i in range(0, len(vocab), 8)]
    prefixes += ["~", "~＊", "~ \n", "~花花花", "~" + vocab[-1] * 127]
    tokens, rows = json.loads(
        subprocess.check_output(
            ["node", "-e", REFERENCE, str(page)], input=json.dumps(prefixes), text=True
        )
    )
    if tokens != vocab:
        raise ValueError("JS vocabulary mismatch")
    errors = [
        (model.next_probs(p).double() - torch.tensor(row, dtype=torch.double))
        .abs()
        .max()
        .item()
        for p, row in zip(prefixes, rows, strict=True)
    ]
    print(len(vocab), len(errors), max(errors), flush=True)
    if not all(e < 2e-5 for e in errors):
        raise ValueError("JS probability regression")
    return compare_samples(model, [group[str(len(vocab))] for group in pool])


def compare_samples(model, records):
    mismatches = []
    for r in records:
        text, end = model.continuation(r["prompt"], seed=r["seed"])
        if (text, end) != (r["text"], r["ended"]):
            mismatches.append((r["seed"], text != r["text"], end != r["ended"]))
    print("samples", len(records), "mismatches", mismatches, flush=True)
    return not mismatches


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path, nargs="?")
    parser.add_argument("--models", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = args.archive
    if root is None:
        records = [
            json.loads(line)
            for line in Path("corpus/history/finale.jsonl").read_text().splitlines()
        ]
        results = []
        for width in (512, 1024):
            selected = [r for r in records if r["vocab"] == width]
            if [r["seed"] for r in selected] != list(range(30600001, 30600201)):
                raise ValueError("incomplete seed sequence")
            model = Hua.from_pretrained(
                (args.models or Path("models")) / f"Hua-{width}"
            )
            print(width, flush=True)
            results.append(compare_samples(model, selected))
        raise SystemExit(int(not all(results)))
    pool = json.loads((root / "s5/finale/pool.json").read_text())
    if len(pool) != 200:
        raise ValueError("expected 200 groups")
    ok = True
    for n, stage, run in [(512, "s3", "exp/runs/B1225"), (1024, "s5", "winter/B1224")]:
        folder = root / stage
        model = (
            Hua.from_pretrained(args.models / f"Hua-{n}")
            if args.models
            else Hua.from_pretrained(folder / run / "best.pt", folder / "vocab.json")
        )
        ok &= compare(
            model, folder / ("exp" if n == 512 else run) / "choice-local.html", pool
        )
    raise SystemExit(int(not ok))
