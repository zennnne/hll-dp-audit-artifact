"""Down-sampling per Dickens Alg 1b — the mechanism of pure ε · Dickens Thm 2.4 + Alg 1b"""

import numpy as np
import pytest

from dpsketch.audit import HLLEstimateScorer, multirun, neighbouring_datasets
from dpsketch.sketches import (
    DownsampledHLL,
    HyperLogLog,
    blake2b_hash,
    downsample,
    hll_estimate,
    keyed_mix,
    n0,
    retention_prob,
)
from dpsketch.sketches.downsample import split_trial_key
from dpsketch.stats import bonferroni_alpha

LN2 = np.log(2)
KEYS = np.random.default_rng(0).integers(0, 2**64, size=200, dtype=np.uint64)


# --- π₀ and n₀ ------------------------------------------------------------------

def test_ln2_gives_half_retention():
    assert retention_prob(LN2) == pytest.approx(0.5, rel=1e-12)


@pytest.mark.parametrize("p", [4, 6, 8, 10, 12, 16])
def test_ln2_gives_n0_equal_to_2_to_the_p_plus_1(p):
    assert n0(p, LN2) == pytest.approx(2 ** (p + 1), rel=1e-12)


def test_n0_is_eq9_for_other_eps():
    assert n0(10, 2.0) == pytest.approx(1024 / (1 - np.exp(-2.0)))


@pytest.mark.parametrize("eps", [0, -1, np.inf, np.nan])
def test_rejects_bad_eps(eps):
    with pytest.raises(ValueError):
        retention_prob(eps)
    with pytest.raises(ValueError):
        DownsampledHLL(np.arange(3, dtype=np.uint64), p=4, eps=eps)


# --- the down-sampler ----------------------------------------------------------

@pytest.mark.parametrize("eps", [0.5, LN2, 2.0])
def test_kept_fraction_is_close_to_pi0(eps):
    data = np.arange(10**5, dtype=np.uint64)
    pi0 = retention_prob(eps)
    kept = len(downsample(data, np.uint64(0x5EED), eps))
    # binomial(n, π₀) → deviating from the mean by more than 5σ has probability < 10⁻⁶
    sd = np.sqrt(len(data) * pi0 * (1 - pi0))
    assert abs(kept - len(data) * pi0) < 5 * sd


def test_same_sample_key_keeps_same_set():
    data = np.random.default_rng(3).integers(0, 2**64, size=5000, dtype=np.uint64)
    key = np.uint64(0xABCDEF)
    np.testing.assert_array_equal(downsample(data, key, LN2), downsample(data, key, LN2))
    # an item is kept/dropped the same way whatever other items it is with (a per-item hash, not a coin)
    kept_sub = downsample(data[:1000], key, LN2)
    np.testing.assert_array_equal(np.sort(kept_sub), np.intersect1d(downsample(data, key, LN2), data[:1000]))


def test_different_sample_keys_keep_different_sets():
    data = np.arange(5000, dtype=np.uint64)
    a, b = downsample(data, np.uint64(1), LN2), downsample(data, np.uint64(2), LN2)
    assert not np.array_equal(a, b)


# --- mechanism ----------------------------------------------------------------

def test_trial_key_splits_into_distinct_sketch_and_sample_keys():
    key_sketch, key_sample = split_trial_key(KEYS)
    np.testing.assert_array_equal(key_sketch, KEYS)
    assert np.count_nonzero(key_sketch == key_sample) == 0


def test_keep_decision_is_uncorrelated_with_sketch_hash():
    # key_sample derives from the same key as key_sketch → check that keeping is not biased by the register index the item lands in
    data = np.arange(2000, dtype=np.uint64)
    key_sketch, key_sample = split_trial_key(KEYS)
    kept = np.stack([np.isin(data, downsample(data, k, LN2)) for k in key_sample])
    idx = keyed_mix(data[None, :], key_sketch[:, None]) >> np.uint64(60)  # p=4 → 16 register
    rates = np.array([kept[idx == j].mean() for j in range(16)])
    # each register has ~25000 (trial, item) → sd of the fraction ≈ 0.003 · tolerance 5σ
    assert np.all(np.abs(rates - 0.5) < 0.016)


@pytest.mark.parametrize("hash_fn", [keyed_mix, blake2b_hash])
def test_state_is_hll_of_kept_items_under_sketch_key(hash_fn):
    # Alg 1b by definition, trial by trial: keep with key_sample, then build HLL with key_sketch
    # blake2b loops in Python per element → fewer data/trials to stay fast
    n, n_trials = (300, 20) if hash_fn is keyed_mix else (40, 5)
    data = np.random.default_rng(6).integers(0, 2**64, size=n, dtype=np.uint64)
    keys = KEYS[:n_trials]
    states = DownsampledHLL(data, p=6, eps=LN2, hash=hash_fn).sample(keys)
    key_sketch, key_sample = split_trial_key(keys)
    for i in range(n_trials):
        kept = downsample(data, key_sample[i], LN2, hash=hash_fn)
        expected = HyperLogLog(kept, p=6, hash=hash_fn).sample(key_sketch[i:i + 1])[0]
        np.testing.assert_array_equal(states[i], expected)


def test_state_is_function_of_key_only():
    mech = DownsampledHLL(np.arange(100, dtype=np.uint64), p=4, eps=LN2)
    np.testing.assert_array_equal(mech.sample(KEYS), mech.sample(KEYS))


@pytest.mark.parametrize("hash_fn", [keyed_mix, blake2b_hash])
def test_chunking_does_not_change_result(hash_fn):
    # smaller chunks with blake2b (Python loop per element), still forcing several chunks
    n, max_chunk_cells = (500, 1000) if hash_fn is keyed_mix else (40, 80)
    keys = KEYS if hash_fn is keyed_mix else KEYS[:20]
    data = np.arange(n, dtype=np.uint64)
    np.testing.assert_array_equal(
        DownsampledHLL(data, p=6, eps=LN2, hash=hash_fn).sample(keys),
        DownsampledHLL(data, p=6, eps=LN2, max_chunk_cells=max_chunk_cells, hash=hash_fn).sample(keys),
    )


def test_downsampling_lowers_the_estimate_by_pi0():
    data = np.random.default_rng(7).integers(0, 2**64, size=20000, dtype=np.uint64)
    est = hll_estimate(DownsampledHLL(data, p=12, eps=LN2).sample(KEYS[:30]))
    # Alg 1b returns N̂(S)/π₀ → Ê/π₀ must be close to n
    assert abs(est.mean() / retention_prob(LN2) / len(data) - 1) < 0.03


# --- audit on both sides of n₀ ----------------------------------------------------------

@pytest.mark.parametrize("n_over_n0", [2, 0.5], ids=["n>n0", "n<n0"])
def test_audit_at_ln2_on_both_sides_of_n0(n_over_n0):
    # pure ε · Dickens Thm 2.4 + Alg 1b · p=4 → n₀=32 · 2 tracer points, not the main grid → never claim these numbers
    p = 4
    n = int(n_over_n0 * n0(p, LN2))
    d0, d1 = neighbouring_datasets(n, np.random.default_rng(20260924))
    result = multirun(
        DownsampledHLL(d0, p, LN2),
        DownsampledHLL(d1, p, LN2),
        [HLLEstimateScorer()],
        T_search=10**4,
        T_eval=10**4,
        alpha_point=bonferroni_alpha(2),
        rng_seed=np.random.default_rng(1),
    )
    assert np.isfinite(result.eps_lb)
    assert result.eps_lb >= 0


def test_build_registers_requires_sample_keys_and_pi0_together():
    from dpsketch.sketches.hll import build_registers

    data = np.arange(10, dtype=np.uint64)
    with pytest.raises(ValueError):
        build_registers(data, 4, KEYS[:3], 1000, sample_keys=KEYS[:3])
    with pytest.raises(ValueError):
        build_registers(data, 4, KEYS[:3], 1000, pi0=0.5)
