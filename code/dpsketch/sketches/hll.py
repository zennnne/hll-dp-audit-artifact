"""Plain HyperLogLog (no down-sampling yet) — the core mechanism of Part A"""

from collections.abc import Callable

import numpy as np

from dpsketch.sketches.hashing import keyed_mix, to_unit_interval

DEFAULT_CHUNK_CELLS = 1 << 22  # number of hashes (trial × item) per chunk — bounds RAM when n and T are large

HashFn = Callable[[np.ndarray, np.ndarray], np.ndarray]  # h(x, key) -> uint64 · broadcasts like keyed_mix


def check_precision(p: int) -> None:
    """Check p ∈ [4, 16] — shared by `HyperLogLog`, `DownsampledHLL` and `NestedVersionsHLL`"""
    if not 4 <= p <= 16:
        raise ValueError(f"p must be in [4, 16] (got {p})")


class HyperLogLog:
    """M(D) = HLL register state after building D with the trial's hash key · releases only the registers (no estimate, no key)

    `2^p` registers · index = top p bits of the hash · ρ = leading zeros of the remaining 64−p bits + 1 · empty register = 0
    D is inserted as given (no dedupe here) — idempotence and order-invariance must come from the max update itself
    `hash` = backend for h_key (normally `keyed_mix`) — can be swapped for `blake2b_hash`, for cross-checking only
    """

    claim_under_test = "tracer — vanilla HLL, not a test of Thm 2.4 or Thm 2.5"

    def __init__(
        self,
        data: np.ndarray,
        p: int,
        max_chunk_cells: int = DEFAULT_CHUNK_CELLS,
        hash: HashFn = keyed_mix,
    ):
        check_precision(p)
        self.data = np.asarray(data, dtype=np.uint64)
        self.p = p
        self.max_chunk_cells = max_chunk_cells
        self.hash = hash

    def sample(self, keys: np.ndarray) -> np.ndarray:
        return build_registers(self.data, self.p, keys, self.max_chunk_cells, hash=self.hash)


def build_registers(
    data: np.ndarray,
    p: int,
    sketch_keys: np.ndarray,
    max_chunk_cells: int,
    sample_keys: np.ndarray | None = None,
    pi0: float | None = None,
    hash: HashFn = keyed_mix,
) -> np.ndarray:
    """Register state (T, 2^p) of `data` per key · without `sample_keys` → plain HLL

    With `sample_keys` (+ `pi0`) → down-sampling per Dickens Alg 1b: item x is inserted iff h_sample(x) < π₀
    The check uses the key_sample of the same chunk whose registers are being built — no row positions leak out of this function
    `hash` = one backend for both register index/ρ and the down-sampling keep decision (normally `keyed_mix`)
    """
    sketch_keys = np.asarray(sketch_keys, dtype=np.uint64)
    if (sample_keys is None) != (pi0 is None):
        raise ValueError("`sample_keys` and `pi0` must be passed together (down-sampling) or not at all")
    if sample_keys is not None:
        sample_keys = np.asarray(sample_keys, dtype=np.uint64)
    m = 1 << p
    states = np.zeros((len(sketch_keys), m), dtype=np.uint8)
    trials_per_chunk = max(1, max_chunk_cells // max(1, len(data)))
    for start in range(0, len(sketch_keys), trials_per_chunk):
        chunk = np.arange(start, min(start + trials_per_chunk, len(sketch_keys)))
        idx, rho = _index_and_rho(hash(data[None, :], sketch_keys[chunk, None]), p)
        if sample_keys is not None:
            kept = to_unit_interval(hash(data[None, :], sample_keys[chunk, None])) < pi0
            rho = np.where(kept, rho, np.uint8(0))
        flat = (np.arange(len(chunk))[:, None] * m + idx).ravel()
        np.maximum.at(states[chunk[0]:chunk[-1] + 1].reshape(-1), flat, rho.ravel())
    return states


def hll_estimate(states: np.ndarray) -> np.ndarray:
    """Ê of Flajolet et al. 2007 per row + linear counting in the small range (no large-range correction needed with a 64-bit hash)"""
    states = np.asarray(states)
    m = states.shape[1]
    raw = _alpha(m) * m**2 / np.sum(np.exp2(-states.astype(np.float64)), axis=1)
    zeros = np.count_nonzero(states == 0, axis=1)
    with np.errstate(divide="ignore"):
        linear = m * np.log(m / zeros)
    return np.where((raw <= 2.5 * m) & (zeros > 0), linear, raw)


def _alpha(m: int) -> float:
    return {16: 0.673, 32: 0.697, 64: 0.709}.get(m, 0.7213 / (1 + 1.079 / m))


def _index_and_rho(h: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    width = 64 - p
    idx = (h >> np.uint64(width)).astype(np.intp)
    rest = h & np.uint64((1 << width) - 1)
    rho = (width + 1 - _bit_length(rest)).astype(np.uint8)
    return idx, rho


def _bit_length(w: np.ndarray) -> np.ndarray:
    """Exact bit_length of uint64 via frexp — converts to float only values of ≤ 53 bits (exact, no rounding)

    Converting a full uint64 to float rounds up near 2^k → bit_length off by 1 · so the low 11 bits are dropped first for large values
    """
    hi = w >> np.uint64(11)
    return np.where(hi > 0, np.frexp(hi.astype(np.float64))[1] + 11, np.frexp(w.astype(np.float64))[1])
