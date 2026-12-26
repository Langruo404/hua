"""S4 C / S5 objective. Metrics use unweighted, non-padding targets."""

import torch
from torch.nn.utils import clip_grad_norm_
from torch.nn.utils.rnn import pad_sequence

from .model import forward


def batch_loss(weights, vocab, texts, short=3.0, eos=2.25, pad=0):
    if not texts or any(not 1 <= len(s) <= 127 or set(s) & set("~＊") for s in texts):
        raise ValueError("expected nonempty poems of at most 127 characters")
    rows = [torch.tensor([0, *vocab.encode(s), 0]) for s in texts]
    data = pad_sequence(rows, batch_first=True, padding_value=-1)
    x, y = data[:, :-1], data[:, 1:]
    valid = y >= 0
    probs = forward(x.masked_fill(x < 0, pad), weights)
    targets = y[valid]
    nll = -probs[valid].gather(1, targets[:, None]).flatten().clamp_min(1e-30).log()
    scale = torch.where(valid.sum(1) <= 36, float(short), 1.0)[:, None].expand_as(y)[
        valid
    ]
    scale[targets == 0] *= eos
    return (scale * nll).sum() / scale.sum(), nll, targets


def step(expansion, optimizer, texts, **options):
    optimizer.zero_grad(set_to_none=True)
    loss, _, _ = batch_loss(expansion.merged(), expansion.vocab, texts, **options)
    loss.backward()
    params = [p for group in optimizer.param_groups for p in group["params"]]
    norm = clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    optimizer.step()
    return loss.item(), norm.item()


@torch.no_grad()
def evaluate(weights, vocab, texts, old=512, mid=768, batch_size=8):
    """Accumulate per-target metrics across batches. Empty bands stay missing."""
    if not texts:
        raise ValueError("empty evaluation set")
    losses, ids, whole = [], [], []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        _, n, y = batch_loss(weights, vocab, batch)
        losses.append(n.double())
        ids.append(y)
        whole.extend(
            torch.full((len(s) + 1,), max(vocab.encode(s)) < old) for s in batch
        )
    n, y = torch.cat(losses), torch.cat(ids)
    masks = {
        "all": y >= 0,
        "old": y < old,
        "new": y >= old,
        "old_poem": torch.cat(whole),
        "s4": (y >= old) & (y < mid),
        "s5": y >= mid,
    }
    return {
        k: {"n": int(m.sum()), "nll": n[m].mean().item() if m.any() else None}
        for k, m in masks.items()
    }


def select(history, baseline, old_reference, bands=("s4", "s5")):
    """Return the eligible epoch with minimum (new, all, epoch), or None."""
    eligible = []
    for epoch, metrics in history.items():
        old = metrics["old_poem"]["nll"]
        if old is None or not old <= 1.1 * old_reference:
            continue
        if all(
            metrics[k]["n"]
            and baseline[k]["n"]
            and metrics[k]["nll"] < baseline[k]["nll"]
            for k in bands
        ):
            eligible.append((metrics["new"]["nll"], metrics["all"]["nll"], epoch))
    return min(eligible)[2] if eligible else None
