"""
Shared utility helpers for seeding, power-of-two sizing, and chunked inference.
"""
import random
import numpy as np


def next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)


def run_chunked_inference(items, fn, chunk_size=2000):
    out = []
    for i in range(0, len(items), chunk_size):
        out.extend([fn(x) for x in items[i:i + chunk_size]])
    return np.array(out)
