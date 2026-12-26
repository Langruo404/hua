import argparse

import torch

from hua import Hua

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--vocab")
    parser.add_argument("--prompt", default="花兒")
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--limit", type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = Hua.from_pretrained(args.model, args.vocab)
    print(
        args.prompt
        + model.generate(args.prompt, args.temperature, args.seed, args.limit)
    )
