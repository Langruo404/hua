import torch

from .checkpoint import load
from .model import forward
from .sampling import draws, sample


class Hua:
    def __init__(self, weights, vocab):
        self.weights = weights
        self.vocab = vocab

    @classmethod
    def from_pretrained(cls, local_path, vocab_path=None):
        return cls(*load(local_path, vocab_path))

    @torch.inference_mode()
    def next_probs(self, prefix):
        """Literal prefix including any boundary token supplied by caller."""
        return forward(
            torch.tensor([self.vocab.encode(prefix)], dtype=torch.long), self.weights
        )[0, -1]

    def continuation(
        self, prompt="", temperature=0.85, seed=20261224, max_new_tokens=64
    ):
        """Return raw suffix and whether EOS was sampled."""
        if set(prompt) & set("~＊") or len(prompt) >= 128 or max_new_tokens < 0:
            raise ValueError("invalid prompt or length")
        stream = draws(seed)
        text = ""
        for _ in range(min(max_new_tokens, 128 - len(prompt))):
            token = sample(
                self.next_probs("~" + prompt + text), next(stream), temperature
            )
            if token == 0:
                return text, True
            text += self.vocab.tokens[token]
        return text, False

    def generate(self, prompt="", temperature=0.85, seed=20261224, max_new_tokens=64):
        return self.continuation(prompt, temperature, seed, max_new_tokens)[0]
