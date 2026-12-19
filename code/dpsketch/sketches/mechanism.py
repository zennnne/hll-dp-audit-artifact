"""Seam of the mechanism M(D) — the harness sees a mechanism only through this protocol"""

from typing import Protocol

import numpy as np


class Mechanism(Protocol):
    """M(D) already bound to a dataset · the per-trial key is the only input = the randomness DP is defined over

    `sample(keys)` : keys (T,) uint64 → states (T, m) — row i is the sketch state released by trial i
    No internal randomness: the output must be a pure function of the key (seed discipline)
    """

    def sample(self, keys: np.ndarray) -> np.ndarray: ...
