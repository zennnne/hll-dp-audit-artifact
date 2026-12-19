"""Mechanisms M(D) — sketches that receive the secret hash seed from outside

HyperLogLog (core) · Bloom / Count-Min (Part C) · down-sampling for pure ε
Every class takes its seed (per-trial key) via `sample(keys)` and never draws randomness itself — the audit side controls seed draws
`keyed_mix` = keyed 64-bit mixer (default backend) · `blake2b_hash` = alternative backend, for cross-checking only
— the two are interchangeable via the `hash` parameter of `HyperLogLog`/`DownsampledHLL` since their signatures match (numpy broadcasting)
`hll_estimate` = Ê from the register state, for scorers (not part of the mechanism's output)
`DownsampledHLL` = HLL + Dickens Alg 1b = the main audited mechanism (pure ε · Thm 2.4) · `retention_prob` = π₀ · `n0` = n₀ per eq. (9)
Every mechanism implements the `Mechanism` protocol (`sample(keys) -> states`) and has a `claim_under_test` attribute naming the claim being tested
`NestedReleaseHLL` = Part B (S1): releases S_1..S_T of HLL + Alg 1b under one key, concatenated into one row (width T·m)
Randomized response lives here too because it plugs into the same harness
"""

from dpsketch.sketches.downsample import DownsampledHLL, downsample, n0, retention_prob
from dpsketch.sketches.hashing import blake2b_hash, keyed_mix
from dpsketch.sketches.hll import HyperLogLog, hll_estimate
from dpsketch.sketches.mechanism import Mechanism
from dpsketch.sketches.nested import NestedReleaseHLL
from dpsketch.sketches.rr import RandomizedResponse

__all__ = [
    "DownsampledHLL", "HyperLogLog", "Mechanism", "NestedReleaseHLL", "RandomizedResponse",
    "blake2b_hash", "downsample", "hll_estimate", "keyed_mix", "n0", "retention_prob",
]
