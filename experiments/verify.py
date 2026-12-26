"""Verify historical numeric records with the standard library alone."""

import argparse
import collections
import hashlib
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def check(ok, label):
    if not ok:
        raise ValueError(label)


def verify(folder):
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split()
        check(hashlib.sha256((folder / name).read_bytes()).hexdigest() == sha, name)
    ablation = {r["model"]: r["metrics"] for r in read(folder / "ablation.jsonl")}
    check(
        ablation["T"]["tv"][1] < ablation["C"]["tv"][1]
        and ablation["D"]["tv"][1] < ablation["U"]["tv"][1],
        "teacher",
    )
    check(
        ablation["U"]["novel"][1] > ablation["C"]["novel"][1]
        and ablation["D"]["novel"][1] > ablation["T"]["novel"][1],
        "pair penalty",
    )
    pools = {r["pool"]: r for r in read(folder / "sampling.jsonl")}
    check(len(pools) == 39 and all(r["n"] == 1000 for r in pools.values()), "sampling")
    check(
        [pools["s5/candidate"][k] for k in ("repeat", "truncated", "empty", "hits")]
        == [24, 55, 0, 0],
        "S5 sampling",
    )
    probes = read(folder / "probes.jsonl")
    check(len(probes) == 7 and probes[-1]["loss"] == 2.9668, "S1")
    runs = {r["run"]: r for r in read(folder / "runs.jsonl")}
    check(len(runs) == 47, "run count")
    for name, r in runs.items():
        for i, e in enumerate(r["history"]):
            v = e["val"]
            check(
                e["epoch"] == i and v["all"]["n"] == v["old"]["n"] + v["new"]["n"], name
            )
            check(
                abs(
                    sum(v[k]["n"] * (v[k]["nll"] or 0) for k in ("old", "new"))
                    / v["all"]["n"]
                    - v["all"]["nll"]
                )
                < 1e-6,
                name,
            )
    for stage, groups, winner in [("s2", "ABCD", "C1225"), ("s3", "AB", "B1225")]:
        groups_by_loss = {}
        for group in groups:
            best = []
            for seed in (1224, 1225, 1226):
                name = f"{group}{seed}"
                loss, epoch = min(
                    (e["val"]["all"]["nll"], e["epoch"])
                    for e in runs[f"{stage}/{name}"]["history"]
                )
                best.append((loss, name, epoch))
            groups_by_loss[group] = statistics.mean(x[0] for x in best), sorted(best)[1]
        selected = min(groups_by_loss.values())[1]
        check(selected[1] == winner, stage)
        print(stage, selected)

    def ranked(name):
        run = runs["s5/" + name]
        history = run["history"]
        base = history[0]["val"]
        eligible = []
        for row in history:
            val = row["val"]
            ok = val["old_poem"]["nll"] <= 1.1 * run["config"]["old_ref"] and all(
                val[k]["nll"] < base[k]["nll"] for k in ("s4", "s5")
            )
            check(ok == row["eligible"], name)
            if ok:
                eligible.append(
                    (val["new"]["nll"], val["all"]["nll"], row["epoch"], name)
                )
        return min(eligible)

    check(min(ranked(c + "1225") for c in "ABC")[-1] == "B1225", "S5 route")
    winner = sorted(ranked(f"B{s}") for s in (1224, 1225, 1226))[1]
    check(winner[2:] == (6, "B1224"), "S5 median")
    print("s5", winner)
    ratings = read(folder / "stage-ratings.jsonl")
    groups = collections.defaultdict(dict)
    for r in ratings:
        key = r["stage"], r["reader"], r["pair"]
        check(r["model"] not in groups[key], key)
        groups[key][r["model"]] = r
    check(len(ratings) == 1840 and len(groups) == 900, "stage ratings")
    for key, g in groups.items():
        check(
            len(g) == (3 if key[0] == "swap" else 2)
            and len({r["sample_index"] for r in g.values()}) == 1,
            key,
        )
    for stage in ("s4-A", "s4-B", "s4-C", "s4-D", "s5", "swap"):
        for reader in (1, 2):

            def natural(model, stage=stage, reader=reader):
                values = [
                    g[model]["natural"]
                    for (s, j, _), g in groups.items()
                    if (s, j) == (stage, reader)
                ]
                check(len(values) == 20, stage)
                return statistics.mean(values)

            if stage == "swap":
                check(natural("E") < min(natural("B"), natural("C")), stage)
            elif stage == "s5":
                check(natural("C") >= natural("B"), stage)
            else:
                check(natural("768") < natural("512"), stage)
    votes = collections.Counter(
        r["model"] for r in ratings if r["stage"] == "blind200" and r["preferred"]
    )
    check(
        votes == {"B": 317, "C": 260}
        and sum(k[0] == "blind200" for k in groups) == 600,
        "blind200",
    )
    print(
        len(runs),
        "runs,",
        sum(len(r["history"]) for r in runs.values()),
        "history rows,",
        len(ratings),
        "stage ratings",
    )
    return runs


def verify_text(folder, runs):
    inventory = read(folder / "inventory.jsonl")
    for item in inventory:
        p = folder / item["file"]
        check(hashlib.sha256(p.read_bytes()).hexdigest() == item["sha256"], p)
        data = read(p)
        check(
            len(data) == item["rows"]
            and sum(len(r["text"]) for r in data) == item["chars"],
            p,
        )
    check(not any(r.get("excluded") for r in inventory), "full review copy required")
    for r in runs.values():
        val = read(folder / (r["data"] + "-val.jsonl"))
        check(
            sum(len(x["text"]) + 1 for x in val) == r["history"][0]["val"]["all"]["n"],
            r["run"],
        )
    before, after = [read(folder / f"s4-{c}-train.jsonl") for c in "CE"]
    check(
        sum(a != b for a, b in zip(before, after, strict=True)) == 48
        and sum(len(r["text"]) for r in before)
        == sum(len(r["text"]) for r in after)
        == 116470,
        "replacement",
    )
    final = read(folder / "finale.jsonl")
    check(
        len(final) == 800
        and {(r["group"], r["vocab"]) for r in final}
        == {(i, v) for i in range(1, 201) for v in (384, 512, 768, 1024)},
        "finale",
    )
    print(len(inventory), "verified text files")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--review", type=Path)
    args = p.parse_args()
    runs = verify(HERE / "numeric")
    if args.review:
        verify_text(args.review, runs)
