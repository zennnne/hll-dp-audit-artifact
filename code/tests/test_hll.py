"""HLL + keyed mixer — the core mechanism of Part A"""

import hashlib
import time

import numpy as np
import pytest

from dpsketch.audit import HLLEstimateScorer, multirun, neighbouring_datasets
from dpsketch.sketches import HyperLogLog, blake2b_hash, hll_estimate, keyed_mix
from dpsketch.stats import bonferroni_alpha

KEYS = np.random.default_rng(0).integers(0, 2**64, size=200, dtype=np.uint64)


# --- keyed mixer --------------------------------------------------------

def test_mixer_same_key_same_hash():
    x = np.arange(1000, dtype=np.uint64)
    key = np.uint64(0xDEADBEEF12345678)
    np.testing.assert_array_equal(keyed_mix(x, key), keyed_mix(x, key))


def test_mixer_different_keys_give_different_hashes():
    x = np.arange(1000, dtype=np.uint64)
    h1 = keyed_mix(x, np.uint64(1))
    h2 = keyed_mix(x, np.uint64(2))
    # different random oracles → almost no value coincides (collision probability per value 2⁻⁶⁴)
    assert np.count_nonzero(h1 == h2) == 0


def test_mixer_is_injective_in_x_for_fixed_key():
    x = np.arange(10**5, dtype=np.uint64)
    assert len(np.unique(keyed_mix(x, np.uint64(7)))) == len(x)


def test_mixer_bits_look_balanced():
    # every hash bit must be 1 about half the time — catches a mixer that forgot a shift/multiply
    h = keyed_mix(np.arange(10**5, dtype=np.uint64), np.uint64(99))
    bits = (h[:, None] >> np.arange(64, dtype=np.uint64)) & np.uint64(1)
    assert np.all(np.abs(bits.mean(axis=0) - 0.5) < 0.01)


def test_mixer_broadcasts_keys_against_data():
    x = np.arange(5, dtype=np.uint64)
    h = keyed_mix(x[None, :], KEYS[:3, None])
    assert h.shape == (3, 5)
    np.testing.assert_array_equal(h[1], keyed_mix(x, KEYS[1]))


# --- blake2b cross-check backend ------------------------------------

def test_blake2b_hash_matches_hashlib_per_element():
    x = np.array([0, 1, 2, 2**32, 2**64 - 1], dtype=np.uint64)
    key = np.uint64(0xDEADBEEF)
    key_bytes = int(key).to_bytes(8, "little")
    expected = [
        int.from_bytes(
            hashlib.blake2b(int(v).to_bytes(8, "little"), key=key_bytes, digest_size=8).digest(), "little"
        )
        for v in x
    ]
    np.testing.assert_array_equal(blake2b_hash(x, key), expected)


def test_blake2b_hash_broadcasts_keys_against_data():
    x = np.arange(5, dtype=np.uint64)
    keys = np.random.default_rng(0).integers(0, 2**64, size=3, dtype=np.uint64)
    h = blake2b_hash(x[None, :], keys[:, None])
    assert h.shape == (3, 5)
    np.testing.assert_array_equal(h[1], blake2b_hash(x, keys[1]))


def test_blake2b_hash_same_key_same_hash():
    x = np.arange(20, dtype=np.uint64)
    key = np.uint64(7)
    np.testing.assert_array_equal(blake2b_hash(x, key), blake2b_hash(x, key))


def test_blake2b_hash_different_keys_give_different_hashes():
    x = np.arange(20, dtype=np.uint64)
    h1, h2 = blake2b_hash(x, np.uint64(1)), blake2b_hash(x, np.uint64(2))
    assert np.count_nonzero(h1 == h2) == 0


# --- HLL mechanism -----------------------------------------------------------

@pytest.mark.parametrize("p", [4, 6, 10])
def test_hll_has_2_to_the_p_registers(p):
    states = HyperLogLog(np.arange(50, dtype=np.uint64), p).sample(KEYS)
    assert states.shape == (len(KEYS), 2**p)


def test_hll_empty_registers_are_zero_and_filled_are_positive():
    states = HyperLogLog(np.arange(3, dtype=np.uint64), p=10).sample(KEYS)
    # 3 items land in at most 3 registers · ρ ≥ 1 whenever there is an item
    assert np.all(np.count_nonzero(states, axis=1) <= 3)
    assert np.all(np.count_nonzero(states, axis=1) >= 1)


@pytest.mark.parametrize("hash_fn", [keyed_mix, blake2b_hash])
def test_hll_is_idempotent(hash_fn):
    # blake2b loops in Python per element → fewer keys to stay fast (still covers all keyed_mix cases)
    keys = KEYS if hash_fn is keyed_mix else KEYS[:20]
    data = np.arange(40, dtype=np.uint64)
    with_dupes = np.concatenate([data, data[:25], data[::3]])
    np.testing.assert_array_equal(
        HyperLogLog(data, p=4, hash=hash_fn).sample(keys),
        HyperLogLog(with_dupes, p=4, hash=hash_fn).sample(keys),
    )


@pytest.mark.parametrize("hash_fn", [keyed_mix, blake2b_hash])
def test_hll_is_order_invariant(hash_fn):
    keys = KEYS if hash_fn is keyed_mix else KEYS[:20]
    data = np.random.default_rng(1).integers(0, 2**64, size=60, dtype=np.uint64)
    shuffled = np.random.default_rng(2).permutation(data)
    np.testing.assert_array_equal(
        HyperLogLog(data, p=6, hash=hash_fn).sample(keys),
        HyperLogLog(shuffled, p=6, hash=hash_fn).sample(keys),
    )


def test_hll_state_is_function_of_key_only():
    hll = HyperLogLog(np.arange(30, dtype=np.uint64), p=4)
    np.testing.assert_array_equal(hll.sample(KEYS), hll.sample(KEYS))
    assert not np.array_equal(hll.sample(KEYS[:1]), hll.sample(KEYS[1:2]))


@pytest.mark.parametrize("hash_fn", [keyed_mix, blake2b_hash])
def test_hll_register_matches_scalar_definition(hash_fn):
    # by definition, item by item: index = top p bits · ρ = leading zeros of the remaining 64−p bits + 1
    p, data, key = 4, np.arange(20, dtype=np.uint64), KEYS[0]
    expected = np.zeros(2**p, dtype=np.uint8)
    for h in hash_fn(data, key):
        h = int(h)
        idx, rest = h >> (64 - p), h & ((1 << (64 - p)) - 1)
        rho = (64 - p) - rest.bit_length() + 1
        expected[idx] = max(expected[idx], rho)
    np.testing.assert_array_equal(HyperLogLog(data, p, hash=hash_fn).sample(KEYS[:1])[0], expected)


@pytest.mark.parametrize("hash_fn", [keyed_mix, blake2b_hash])
def test_hll_chunking_does_not_change_result(hash_fn):
    # smaller chunks with blake2b (Python loop per element), still forcing several chunks
    n, max_chunk_cells = (500, 1000) if hash_fn is keyed_mix else (40, 80)
    keys = KEYS if hash_fn is keyed_mix else KEYS[:20]
    data = np.arange(n, dtype=np.uint64)
    hll = HyperLogLog(data, p=6, hash=hash_fn)
    small = HyperLogLog(data, p=6, max_chunk_cells=max_chunk_cells, hash=hash_fn)
    np.testing.assert_array_equal(hll.sample(keys), small.sample(keys))


def test_hll_rejects_bad_precision():
    with pytest.raises(ValueError):
        HyperLogLog(np.arange(3, dtype=np.uint64), p=3)


@pytest.mark.parametrize("p, n", [(10, 5000), (12, 20000), (4, 10)])
def test_hll_estimate_is_close_to_true_cardinality(p, n):
    data = np.random.default_rng(5).integers(0, 2**64, size=n, dtype=np.uint64)
    estimates = hll_estimate(HyperLogLog(data, p).sample(KEYS[:50]))
    # standard error ≈ 1.04/√m · the mean of 50 sketches must be close to n
    assert abs(estimates.mean() / n - 1) < 3 * 1.04 / np.sqrt(2**p) / np.sqrt(50) + 0.02


# --- audit data --------------------------------------------------------

def test_neighbouring_datasets_differ_by_one_new_target():
    d0, d1 = neighbouring_datasets(30, np.random.default_rng(4))
    assert d0.dtype == d1.dtype == np.uint64
    assert len(d1) == 30 and len(np.unique(d1)) == 30
    assert len(d0) == 31
    target = np.setdiff1d(d0, d1)
    assert len(target) == 1
    np.testing.assert_array_equal(np.setdiff1d(d0, target), np.sort(d1))


def test_neighbouring_datasets_fixed_by_rng_data():
    a = neighbouring_datasets(30, np.random.default_rng(4))
    b = neighbouring_datasets(30, np.random.default_rng(4))
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


# --- single-point tracer audit ---------------------------------------------------

def test_hll_tracer_audit_gives_finite_eps_lb_in_seconds():
    # a harness plumbing tracer only: plain HLL without down-sampling → not a test of Dickens Thm 2.4 (pure ε)
    # and not a test of the (ε,δ) of Thm 2.5 · never claim the resulting numbers
    d0, d1 = neighbouring_datasets(30, np.random.default_rng(20260924))
    start = time.perf_counter()
    result = multirun(
        HyperLogLog(d0, p=4),
        HyperLogLog(d1, p=4),
        [HLLEstimateScorer()],
        T_search=10**4,
        T_eval=10**4,
        alpha_point=bonferroni_alpha(1),
        rng_seed=np.random.default_rng(1),
    )
    elapsed = time.perf_counter() - start
    assert np.isfinite(result.eps_lb)
    assert result.eps_lb >= 0
    assert elapsed < 10, f"4×10⁴ sketches took {elapsed:.1f}s"


def test_no_mmh3_anywhere():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    files = [root / "requirements.txt", root / "requirements.lock.txt",
             *root.glob("dpsketch/**/*.py"), *root.glob("experiments/**/*.py")]
    offenders = [f.name for f in files if "mmh3" in f.read_text(encoding="utf-8")]
    assert offenders == []


def test_bit_length_is_exact_at_float_rounding_edges():
    # ρ comes from bit_length · values near 2^k that float rounds up are where a float implementation breaks
    from dpsketch.sketches.hll import _bit_length

    edges = [0, 1, 2, 3, 2**11 - 1, 2**11, 2**11 + 1, 2**53 - 1, 2**53, 2**53 + 1, 2**60 - 1, 2**63, 2**64 - 1]
    got = _bit_length(np.array(edges, dtype=np.uint64))
    assert got.tolist() == [v.bit_length() for v in edges]
