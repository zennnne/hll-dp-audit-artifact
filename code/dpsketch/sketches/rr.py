"""Randomized response — a mechanism with known true ε, used as the harness's sanity gate"""

import numpy as np

from dpsketch.sketches.hashing import splitmix64, to_unit_interval


class RandomizedResponse:
    """Releases the true bit with probability e^ε/(1+e^ε), otherwise flips it → exactly ε-DP

    D₀ = bit 1, D₁ = bit 0 · O = {output=1} → P₀(O)/P₁(O) = e^ε exactly
    randomness comes only from the per-trial key via splitmix64 (no internal RNG)
    """

    claim_under_test = "sanity gate — RR, exactly ε-DP"

    def __init__(self, bit: int, eps: float):
        if bit not in (0, 1):
            raise ValueError(f"bit must be 0 or 1 (got {bit})")
        if not eps > 0:
            raise ValueError(f"ε must be > 0 (got {eps})")
        self.bit = bit
        self.eps = eps
        self._p_truth = np.exp(eps) / (1 + np.exp(eps))

    def sample(self, keys: np.ndarray) -> np.ndarray:
        truthful = to_unit_interval(splitmix64(keys)) < self._p_truth
        out = np.where(truthful, self.bit, 1 - self.bit).astype(np.uint8)
        return out[:, None]
