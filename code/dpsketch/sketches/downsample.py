"""HLL + down-sampling per Dickens Alg 1b — the mechanism audited for **pure ε · Dickens Thm 2.4 + Alg 1b**

Not the (ε,δ) guarantee of vanilla HLL (Thm 2.5 = stretch goal) and not Alg 1c (no phantom elements)
"""

import numpy as np

from dpsketch.sketches.hashing import keyed_mix, splitmix64, to_unit_interval
from dpsketch.sketches.hll import DEFAULT_CHUNK_CELLS, HashFn, check_precision, build_registers

_SAMPLE_KEY_TAG = np.uint64(0x5A4D504C455F4B59)  # domain separation of key_sample from key_sketch


def retention_prob(eps: float) -> float:
    """π₀ = 1 − e^{−ε} — depends on ε only, not on n, k or any estimate"""
    _check_eps(eps)
    return float(-np.expm1(-eps))


def n0(p: int, eps: float) -> float:
    """n₀ = 2^p / (1 − e^{−ε}) per Dickens eq. (9), conservative form (k_max = 2^p for HLL)

    The paper states n₀ inconsistently · at ε = ln 2 this gives 2^{p+1}
    Thm 2.4 covers only n > n₀ · there is no guarantee for n < n₀
    """
    return (1 << p) / retention_prob(eps)


def downsample(data: np.ndarray, key_sample, eps: float, hash: HashFn = keyed_mix) -> np.ndarray:
    """Items kept by Alg 1b under a single `key_sample` = x with h_sample(x) < π₀ (in original order)

    `hash` = the backend the mechanism actually uses — this reference oracle must always follow the same backend
    """
    data = np.asarray(data, dtype=np.uint64)
    return data[_kept(data, np.asarray(key_sample, dtype=np.uint64), retention_prob(eps), hash)]


def split_trial_key(keys):
    """Per-trial key → (key_sketch, key_sample) · key_sketch = the key itself · key_sample = splitmix64(key ⊕ tag)

    The mechanism seam takes one 64-bit key per trial, so it is split into 2 keys here · the two are independent
    in the same sense in which the mixer models a random oracle, not information-theoretically (both come from the same 64 bits)
    """
    keys = np.asarray(keys, dtype=np.uint64)
    return keys, splitmix64(keys ^ _SAMPLE_KEY_TAG)


class DownsampledHLL:
    """M_ε(D) of Dickens Alg 1b — pure ε · Dickens Thm 2.4 + Alg 1b

    Per trial: key → (key_sketch, key_sample) · insert x only if h_sample(x) < π₀ = 1 − e^{−ε}
    using a hash keyed separately from the sketch → release the HLL registers built with key_sketch (no Ê/π₀, no key released)
    ε = the mechanism's parameter, and the upper bound to compare ε_LB with only for n > n₀ (`n0`)
    `hash` = one h_key backend for both registers and keep decisions (normally `keyed_mix`, cross-checked with `blake2b_hash`)
    """

    claim_under_test = "pure ε · Dickens Thm 2.4 + Alg 1b"

    def __init__(
        self,
        data: np.ndarray,
        p: int,
        eps: float,
        max_chunk_cells: int = DEFAULT_CHUNK_CELLS,
        hash: HashFn = keyed_mix,
    ):
        check_precision(p)
        self.data = np.asarray(data, dtype=np.uint64)
        self.p = p
        self.eps = eps
        self.pi0 = retention_prob(eps)
        self.max_chunk_cells = max_chunk_cells
        self.hash = hash

    def sample(self, keys: np.ndarray) -> np.ndarray:
        key_sketch, key_sample = split_trial_key(keys)
        return build_registers(
            self.data, self.p, key_sketch, self.max_chunk_cells,
            sample_keys=key_sample, pi0=self.pi0, hash=self.hash,
        )


def _kept(data, key_sample, pi0, hash: HashFn = keyed_mix) -> np.ndarray:
    return to_unit_interval(hash(data, key_sample)) < pi0


def _check_eps(eps):
    if not (np.isfinite(eps) and eps > 0):
        raise ValueError(f"ε must be a finite positive real (got {eps})")
