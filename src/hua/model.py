"""CPU reference forward pass. Tensor layout follows the archived checkpoints."""

import torch
from torch.nn import functional as F

COLUMNS = ("input.word", "output.word", "bias", "descriptors")


def shapes(size):
    fixed = ["input.meaning", "output.meaning", "pointer.q", "pointer.k"]
    fixed += [f"position.{i}" for i in range(3)]
    for layer in range(2):
        prefix = f"layers.{layer}."
        fixed.extend(prefix + k for k in ("first", "second"))
        fixed.extend(f"{prefix}heads.{i}.{k}" for i in range(2) for k in "qkvo")
    return dict.fromkeys(fixed, (128, 128)) | dict.fromkeys(COLUMNS, (128, size))


def normalize(x):
    return F.rms_norm(x, (128,), eps=1e-6)


def forward(tokens, w):
    """Return [batch,time,vocab] probabilities, including pointer mass."""
    batch, n = tokens.shape
    if not 1 <= n <= 128 or tokens.min() < 0 or tokens.max() >= w["bias"].size(1):
        raise ValueError("invalid context or token ID")
    future = torch.ones(n, n, dtype=torch.bool).triu(1)

    def table(side):
        return w[side + ".word"] + w[side + ".meaning"] @ w["descriptors"]

    def project(x, name):
        return F.linear(x, w[name])

    def attention(h, name, position):
        keys = project(h, name + ".k")
        # Only the first half of each key comes from the previous position.
        previous = F.pad(keys[:, :-1, :64], (0, 0, 1, 0))
        shifted = torch.cat((previous, keys[:, :, 64:]), dim=-1)
        dot = project(h, name + ".q") @ shifted.mT
        logits = dot / (128**0.5) + w[f"position.{position}"][:n, :n]
        return logits.masked_fill(future, -torch.inf)

    state = table("input").T[tokens]
    for layer in range(2):
        name = f"layers.{layer}"
        h = normalize(state)
        for i in range(2):
            head = f"{name}.heads.{i}"
            mixed = attention(h, head, i).softmax(-1) @ project(h, head + ".v")
            state = state + project(mixed, head + ".o")
        hidden = project(normalize(state), name + ".first").relu()
        state = state + project(hidden, name + ".second")
    h = normalize(state)
    words = h @ table("output") + w["bias"][:n]
    joint = torch.cat((words, attention(h, "pointer", 2)), dim=-1).softmax(-1)
    direct, copy = joint.split([words.size(-1), n], dim=-1)
    return direct.scatter_add(-1, tokens[:, None].expand(batch, n, n), copy)
