"""Read a trusted Hua archive. Create new numeric and text-review directories only."""

import argparse
import ast
import csv
import hashlib
import json
import re
from pathlib import Path

DATA = {
    "s2": "s2/data",
    "s3": "s3/data",
    "s4-pilot": "s4/pilot01",
    **{f"s4-{c}": f"s4/data0{i}" for i, c in enumerate("ABCD", 1)},
    "s4-E": "s4/dev15/data",
    "s5": "s5/check20",
}
RUNS = {
    "s2": "s2/runs",
    "s3": "s3/exp/runs",
    "s4": "s4/runs",
    "ablation": "s4/ab14",
    "swap": "s4/dev15",
    "s5": "s5/winter",
}
POOLS = {
    "s2": "s2/samples",
    "s3": "s3/samples",
    **{f"s4-{c}": f"s4/confirm0{i}/samples" for i, c in enumerate("ABCD", 1)},
    "swap": "s4/dev15/samples",
    "s5": "s5/winter/confirm/samples",
}


def require(valid, where):
    if not valid:
        raise ValueError(str(where))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def dump(path, records):
    with path.open("x") as f:
        for row in records:
            print(
                json.dumps(
                    row, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                ),
                file=f,
            )


def numeric(value):
    if isinstance(value, dict):
        return {k: numeric(v) for k, v in value.items()}
    if isinstance(value, list):
        return [numeric(v) for v in value]
    require(value is None or isinstance(value, (int, float)), "expected numeric metric")
    return value


def histories(root, out):
    probes = []
    for line in (root / "results.txt").read_text().splitlines():
        if re.fullmatch(r"\d+ [0-9.e+-]+ [0-9.e+-]+ [0-9.e+-]+", line):
            i, n, a, b = line.split()
            probes.append(
                {
                    "step": int(i),
                    "loss": float(n),
                    "probe1": float(a),
                    "probe2": float(b),
                }
            )
    require([r["step"] for r in probes] == list(range(0, 61, 10)), "S1")
    dump(out / "probes.jsonl", probes)
    measures = []
    for line in (root / "s4/ab14/measure.log").read_text().splitlines():
        tag, raw = line.split(" ", 1)
        require(tag in ("C", "T", "U", "D"), "ablation")
        values = ast.literal_eval(raw)
        measures.append(
            {"model": tag, "metrics": {k: numeric(list(v)) for k, v in values.items()}}
        )
    dump(out / "ablation.jsonl", measures)
    records = []
    for stage, path in RUNS.items():
        for file in sorted((root / path).glob("*/history.jsonl")):
            name = file.parent.name
            require(re.fullmatch(r"(?:base|[A-E])122[456]|[TU]|pilot01", name), name)
            config = json.loads(file.with_name("config.json").read_text())
            data = stage
            if stage == "s4":
                data = "s4-" + ("pilot" if name == "pilot01" else name[0])
            if stage in ("ablation", "swap"):
                data = {"ablation": "s4-D", "swap": "s4-E"}[stage]
            for part in ("train", "val"):
                p = root / DATA[data] / f"{part}.jsonl"
                require(digest(p) in config["hashes"].values(), p)
            keys = [
                "seed",
                "epochs",
                "batch",
                "patience",
                "weight_decay",
                "clip",
                "grad_clip",
                "lr_old",
                "lr_new",
                "unfreeze_epoch",
                "unfreeze",
                "budget",
                "epoch_size",
                "width",
                "init_width",
                "train_chars",
                "val_chars",
                "teacher",
                "unseen_pair",
                "short_multiplier",
                "eos_multiplier",
                "old_ref",
                "threads",
            ]
            params = numeric({k: config[k] for k in keys if k in config})
            for key in ["old", "new", "old_after_warmup"]:
                if key in config:
                    require(
                        all(re.fullmatch(r"[a-z0-9_.]+", x) for x in config[key]), file
                    )
                    params[key] = config[key]
            epochs = []
            for i, r in enumerate(rows(file)):
                require(i == r["epoch"], file)
                metrics = {
                    k: r[k]
                    for k in (
                        "epoch",
                        "targets",
                        "cumulative",
                        "train_online",
                        "grad_norm_max",
                        "grad_norm",
                        "eligible",
                    )
                    if k in r
                }
                metrics["val"] = {k: v for k, v in r["val"].items() if k != "unseen"}
                epochs.append(numeric(metrics))
            records.append(
                {
                    "run": stage + "/" + name,
                    "data": data,
                    "config": params,
                    "history": epochs,
                }
            )
    require(len(records) == 47, len(records))
    dump(out / "runs.jsonl", records)


def scores(root, out):
    # Connect ratings to archived sample rows without copying prompts into the core.
    index = {}
    for stage in ("s2", "s3", "s4-A", "s4-B", "s4-C", "s4-D"):
        base = root / POOLS[stage]
        prompts = (
            {r["pair"]: r["prompt"] for r in table(base / "blind.csv")}
            if stage.startswith("s4")
            else {}
        )
        reference = min(base.glob("*.jsonl"))
        lookup = {(r["prompt"], r["seed"]): i for i, r in enumerate(rows(reference))}
        for r in table(base / "answer.csv"):
            index[stage, int(r["pair"])] = lookup[
                r.get("prompt", prompts.get(r["pair"])), int(r["seed"])
            ]
    for r in table(root / POOLS["swap"] / "key.csv"):
        index["swap", int(r["id"])] = int(r["index"])

    result = []

    def add(stage, j, pair, model, values, win=None):
        nums = list(map(int, values))
        require(
            all(1 <= v <= 5 for v in nums[:4]) and all(v in (0, 1) for v in nums[4:]),
            stage,
        )
        result.append(
            {
                "stage": stage,
                "reader": int(j),
                "pair": int(pair),
                "sample_index": index.get((stage, int(pair)), int(pair)),
                "model": model,
                "poetry": nums[0],
                "inspiration": nums[1],
                "natural": nums[2],
                "style": nums[3],
                "collect": nums[4] if len(nums) > 4 else None,
                "error": nums[5] if len(nums) > 5 else None,
                "preferred": win,
            }
        )

    for s in ("s2", "s3"):
        d = root / POOLS[s]
        keys = table(d / "answer.csv")
        for j in range(1, 2 if s == "s2" else 3):
            sheet = table(
                root / "s2/codex-blind.csv" if s == "s2" else d / f"jury{j}.csv"
            )
            for k, r in zip(keys, sheet, strict=True):
                require(
                    k["pair"] == r["配對"]
                    and k["side"] == r["位置"]
                    and k["run"] in ("original", "C1225", "B1225"),
                    s,
                )
                values = [r[x] for x in ("詩意", "靈氣", "自然", "原有風格")] + [
                    r["收藏"] == "是"
                ]
                add(
                    s,
                    j,
                    k["pair"],
                    k["run"],
                    values,
                    int(r["偏好"] == k["side"]) if s == "s2" else None,
                )
    for c in "ABCD":
        s = "s4-" + c
        d = root / POOLS[s]
        keys = {r["pair"]: r for r in table(d / "answer.csv")}
        for j in (1, 2):
            for r in table(d / f"jury{j}.csv"):
                for side, field in [("L", "left"), ("R", "right")]:
                    model = {"B1225": "512", "candidate": "768"}[keys[r["pair"]][field]]
                    add(
                        s,
                        j,
                        r["pair"],
                        model,
                        [
                            r[side + x]
                            for x in ("poetry", "surprise", "natural", "style", "keep")
                        ],
                        int(r["prefer"] == side),
                    )
    d = root / POOLS["swap"]
    keys = {r["id"]: r for r in table(d / "key.csv")}
    for j in (1, 2):
        for r in table(d / f"j{j}.csv"):
            for side in "XYZ":
                model = keys[r["id"]][side]
                require(model in ("B", "C", "E"), model)
                add(
                    "swap",
                    j,
                    r["id"],
                    model,
                    [r[side + x] for x in ("poetry", "surprise", "natural", "style")],
                )
    for stage, folder, judges in [
        ("blind200", "s4/blind200", 3),
        ("s5", "s5/winter/jury", 2),
    ]:
        d = root / folder
        keys = {(r["judge"], r["id"]): r for r in table(d / "key.csv")}
        for j in range(1, judges + 1):
            for line in (d / f"j{j}/scores.txt").read_text().splitlines():
                if not line.strip():
                    continue
                k, l, r, pref = line.split()
                key = keys[str(j), k]
                for side, tag, values in zip(
                    "LR", {"B": "BC", "C": "CB"}[key["left"]], (l, r), strict=True
                ):
                    add(stage, j, key["index"], tag, values, int(pref == side))
    require(len(result) == 1840, len(result))
    dump(out / "stage-ratings.jsonl", result)


def texts(root, out):
    summary = []

    def write(name, records):
        p = out / (name + ".jsonl")
        dump(p, records)
        summary.append(
            {
                "file": p.name,
                "rows": len(records),
                "chars": sum(len(r["text"]) for r in records),
                "sha256": digest(p),
            }
        )

    write(
        "s1-train",
        [
            {"text": t, "split": "train"}
            for t in (root / "poems.txt").read_text().splitlines()
        ],
    )
    for name, folder in DATA.items():
        for split in ("train", "val", "test"):
            if name == "s4-E" and split == "test":
                continue
            source = rows(root / folder / (split + ".jsonl"))
            require(all(r["split"] == split for r in source), folder)
            write(
                name + "-" + split,
                [{"text": r["text"], "split": split} for r in source],
            )
    counts = []
    for name, folder in POOLS.items():
        order = None
        for p in sorted((root / folder).glob("*.jsonl")):
            require(
                re.fullmatch(
                    r"original|candidate|(?:base|[A-D])122[456]|[BCE]", p.stem
                ),
                p,
            )
            samples = rows(p)
            pairs = [(r["prompt"], r["seed"]) for r in samples]
            if order is None:
                order = pairs
            require(
                len(samples) == 1000 and pairs == order and len(set(pairs)) == 1000, p
            )
            counts.append(
                {
                    "pool": name + "/" + p.stem,
                    "n": len(samples),
                    "repeat": sum(bool(r["repeat"]) for r in samples),
                    "empty": sum(not r["text"] for r in samples),
                    "truncated": sum(not r["ended"] for r in samples),
                    "hits": sum(bool(r["hit"]) for r in samples),
                }
            )
            write(
                name + "-samples-" + p.stem,
                [
                    {k: r[k] for k in ("seed", "prompt", "text", "ended", "repeat")}
                    for r in samples
                ],
            )
    dump(out.parent / "numeric" / "sampling.jsonl", counts)
    pool = json.loads((root / "s5/finale/pool.json").read_text())
    require(len(pool) == 200, "pool")
    final = []
    for i, g in enumerate(pool, 1):
        for n in (384, 512, 768, 1024):
            r = g[str(n)]
            require(r["seed"] == 30600000 + i, i)
            final.append(
                dict(
                    group=i,
                    vocab=n,
                    **{k: r[k] for k in ("seed", "prompt", "text", "ended", "repeat")},
                )
            )
    write("finale", final)
    d = root / "s4/ab14"
    key = {r["id"]: r for r in table(d / "key.csv")}
    syntax = {r["id"]: r for r in table(d / "syntax.csv")}
    dev = []
    for r in table(d / "dev.csv"):
        for side in "ABC":
            mark = syntax[r["id"]][side]
            require(mark == "OK" or mark in r[side], "syntax")
            label = key[r["id"]][side]
            require(label in ("B", "C", "T"), "ablation")
            dev.append(
                {
                    "pair": int(r["id"]),
                    "model": label,
                    "seed": int(key[r["id"]]["seed"]),
                    "text": r[side],
                    "flag": None if mark == "OK" else mark,
                }
            )
    write("ablation", dev)
    dump(out / "inventory.jsonl", summary)


def screen(review, filtered, pattern):
    filtered.mkdir()
    inventory = []
    for entry in rows(review / "inventory.jsonl"):
        source = review / entry["file"]
        keep = []
        for i, r in enumerate(rows(source)):
            if not pattern.search(r.get("prompt", "") + r["text"]):
                keep.append(dict(source_index=i, **r))
        target = filtered / source.name
        dump(target, keep)
        inventory.append(
            {
                "file": target.name,
                "rows": len(keep),
                "excluded": entry["rows"] - len(keep),
                "chars": sum(len(r["text"]) for r in keep),
                "sha256": digest(target),
            }
        )
    dump(filtered / "inventory.jsonl", inventory)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--exclude-pattern",
        type=Path,
        help="private regular expression file for a separate screened copy",
    )
    args = parser.parse_args()
    dest = args.destination
    dest.mkdir(mode=0o700)
    public = dest / "numeric"
    public.mkdir()
    review = dest / "review"
    review.mkdir()
    histories(args.archive, public)
    scores(args.archive, public)
    texts(args.archive, review)
    if args.exclude_pattern:
        screen(
            review,
            dest / "screened",
            re.compile(args.exclude_pattern.read_text().strip()),
        )


if __name__ == "__main__":
    main()
