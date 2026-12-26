"""Keep old columns separate so an optimizer cannot update frozen slices."""

import torch

from .model import COLUMNS
from .vocabulary import Vocabulary


class Expansion:
    def __init__(self, model, extra, seed=1225):
        if not extra:
            raise ValueError("no new characters")
        self.vocab = Vocabulary([*model.vocab.tokens, *extra])
        self.old = {k: x.detach().clone() for k, x in model.weights.items()}
        self.new = {
            k: self.old[k].mean(1, keepdim=True).repeat(1, len(extra)) for k in COLUMNS
        }
        generator = torch.Generator().manual_seed(seed)
        for key in ("input.word", "output.word"):
            self.new[key].normal_(0, 0.01, generator=generator)
        self.new["bias"].fill_(-4)
        for k, x in self.new.items():
            x.requires_grad_(k != "descriptors")

    def merged(self):
        return {
            k: torch.cat([x, self.new[k]], 1) if k in self.new else x
            for k, x in self.old.items()
        }

    def optimizer(self, lr=0.002):
        return torch.optim.AdamW(
            [x for x in self.new.values() if x.requires_grad], lr=lr, weight_decay=0
        )

    def unfreeze(self, optimizer, lr=0.0002):
        params = [
            x.requires_grad_()
            for k, x in self.old.items()
            if k.startswith(("input.", "output.", "layers.", "pointer."))
        ]
        optimizer.add_param_group({"params": params, "lr": lr})
