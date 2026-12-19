"""Part B — nested multi-version release (S1) of HLL + Dickens Alg 1b under one hash seed

Releases S_1..S_T where S_t = sketch of batch_1 ∪ … ∪ batch_t · key_sketch and key_sample are shared by all versions
→ S_t = register-wise max of S_{t−1} and the sketch of batch t (mergeable because of the single seed)
Still tests **pure ε · Dickens Thm 2.4 + Alg 1b** per version · H-B (ε does not grow with T) is a hypothesis the audit tests,
not something the mechanism assumes — hence all T versions are released, not just the last pair
"""

import numpy as np

from dpsketch.sketches.downsample import retention_prob, split_trial_key
from dpsketch.sketches.hashing import keyed_mix
from dpsketch.sketches.hll import DEFAULT_CHUNK_CELLS, HashFn, check_precision, build_registers


class NestedReleaseHLL:
    """M(B₁,…,B_T) = (S_1, …, S_T) concatenated into one row of width T·m · output is a pure function of the per-trial key

    `batches` = list of T batches (uint64) · the per-trial key is split into (key_sketch, key_sample) as in `DownsampledHLL`
    and the same key pair is used for every batch → T = 1 matches `DownsampledHLL` bit for bit
    """

    claim_under_test = "S1 nested release · pure ε · Dickens Thm 2.4 + Alg 1b (all versions under one key)"

    def __init__(
        self,
        batches: list[np.ndarray],
        p: int,
        eps: float,
        max_chunk_cells: int = DEFAULT_CHUNK_CELLS,
        hash: HashFn = keyed_mix,
    ):
        check_precision(p)
        if len(batches) == 0:
            raise ValueError("need at least 1 batch")
        self.batches = [np.asarray(batch, dtype=np.uint64) for batch in batches]
        self.p = p
        self.m = 1 << p
        self.T = len(self.batches)
        self.eps = eps
        self.pi0 = retention_prob(eps)
        self.max_chunk_cells = max_chunk_cells
        self.hash = hash

    def sample(self, keys: np.ndarray) -> np.ndarray:
        key_sketch, key_sample = split_trial_key(keys)
        per_batch = [
            build_registers(
                batch, self.p, key_sketch, self.max_chunk_cells,
                sample_keys=key_sample, pi0=self.pi0, hash=self.hash,
            )
            for batch in self.batches
        ]
        versions = np.maximum.accumulate(np.stack(per_batch, axis=1), axis=1)  # (trials, T, m)
        return versions.reshape(len(key_sketch), self.T * self.m)
