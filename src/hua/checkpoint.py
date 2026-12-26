import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from .model import shapes
from .vocabulary import Vocabulary


def load(path, vocab_path=None):
    path = Path(path)
    if path.is_dir():
        path = path / "model.safetensors"
    vocab = Vocabulary(
        json.loads(
            Path(vocab_path or path.with_name("vocab.json")).read_text(encoding="utf8")
        )
    )
    w = (
        torch.load(path, map_location="cpu", weights_only=True)
        if path.suffix == ".pt"
        else load_file(path)
    )
    expected = shapes(len(vocab.tokens))
    if w.keys() != expected.keys():
        raise ValueError("unexpected checkpoint keys")
    for name, shape in expected.items():
        x = w[name]
        if x.shape != shape or x.dtype != torch.float32 or not torch.isfinite(x).all():
            raise ValueError(f"invalid tensor {name}")
    return w, vocab
