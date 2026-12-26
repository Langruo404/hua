"""Mulberry32 stream compatible with the archived sampler."""

import math


def draws(seed):
    mask = 2**32 - 1
    while True:
        seed = (seed + 0x6D2B79F5) & mask
        x = ((seed >> 15) ^ seed) * (seed | 1) & mask
        x ^= (x + ((x >> 7) ^ x) * (x | 61)) & mask
        yield (x ^ (x >> 14)) / 2**32


def sample(p, u, temperature):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    mass = p.double()
    mass[1] = 0
    cdf = mass.pow(1 / temperature).cumsum(-1)
    if not cdf[-1] > 0:
        raise ValueError("empty sampling distribution")
    return int((cdf <= u * cdf[-1]).sum())
