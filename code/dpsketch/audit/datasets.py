"""Audit data — the pair of neighbouring datasets fixed for every trial · + a sampler of distinct uint64 values, also used for key draws"""

import numpy as np


def neighbouring_datasets(n: int, rng_data: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """D = n distinct uint64 values + a target A not in D → (D₀ = D ∪ {A}, D₁ = D) · k = 1

    Drawn once with `rng_data`, which must be a different object from the key RNG (seed discipline)
    Values are distinct because HLL is idempotent and order-invariant → only the distinct set affects the state
    """
    d0 = draw_distinct_uint64(rng_data, n + 1)  # last one = A
    return d0, d0[:n]


def draw_distinct_uint64(rng: np.random.Generator, n: int) -> np.ndarray:
    """n distinct uint64 values · collision probability ≈ n²/2⁶⁵ — practically never, but if it happens the whole set is redrawn instead of dropping some"""
    while True:
        values = rng.integers(0, 2**64, size=n, dtype=np.uint64)
        if len(np.unique(values)) == n:
            return values
