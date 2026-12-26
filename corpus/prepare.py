"""Small-corpus audit. Preserve user-assigned splits and reject overlap."""

import argparse
import json
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path


def build(rows, tokens, old):
    if (
        not 0 < old < len(tokens)
        or len(set(tokens)) != len(tokens)
        or tokens[:2] != ["~", "＊"]
        or any(len(c) != 1 for c in tokens)
    ):
        raise ValueError("invalid vocabulary or split point")
    stats = {c: [0, set(), set(), set()] for c in tokens[old:]}
    seen = []
    for i, row in enumerate(rows):
        text = row["text"]
        if (
            row["split"] not in ("train", "val", "test")
            or not 1 <= len(text) <= 127
            or set(text) - set(tokens[2:])
        ):
            raise ValueError(f"invalid record {i}")
        clean = "".join(
            c
            for c in text
            if not unicodedata.category(c).startswith("P") and not c.isspace()
        )
        if not clean:
            raise ValueError(f"empty record {i}")
        for j, other in enumerate(seen):
            for a, b in ((clean, other), (other, clean)):
                match = SequenceMatcher(None, a, b, autojunk=False)
                if match.find_longest_match().size >= 16 or match.ratio() >= 0.65:
                    raise ValueError(f"review overlap {j}, {i}")
        seen.append(clean)
        if row["split"] == "train":
            for k, c in enumerate(text):
                if c in stats:
                    s = stats[c]
                    s[0] += 1
                    s[1].add(i)
                    if k:
                        s[2].add(text[k - 1])
                    if k + 1 < len(text):
                        s[3].add(text[k + 1])
    return {
        c: {
            "count": n,
            "poems": len(p),
            "left": len(l),
            "right": len(r),
            "meets": n >= 30 and len(p) >= 10 and min(len(l), len(r)) >= 8,
        }
        for c, (n, p, l, r) in stats.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    rows = data["rows"]
    stats = build(rows, data["tokens"], data["old"])
    args.output.mkdir()
    for split in ("train", "val", "test"):
        with (args.output / f"{split}.jsonl").open("x") as f:
            for row in rows:
                if row["split"] == split:
                    print(json.dumps(row, ensure_ascii=False), file=f)
    (args.output / "coverage.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2)
    )
