"""
Shared utility helpers.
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
