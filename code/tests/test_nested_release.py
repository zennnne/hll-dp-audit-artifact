"""Part B — mechanism releasing nested versions (S1) · HLL + Alg 1b under one key for all versions

Tested only at the seam `sample(keys)` · output of width T·m = S_1..S_T concatenated into one row
"""

import numpy as np

from dpsketch.audit.datasets import draw_distinct_uint64
from dpsketch.sketches import DownsampledHLL, NestedReleaseHLL

LN2 = float(np.log(2))
P = 4
M = 1 << P


def _keys(n, seed=0):
    return draw_distinct_uint64(np.random.default_rng(seed), n)


def _batches(T, b, seed=1):
    return np.split(draw_distinct_uint64(np.random.default_rng(seed), T * b), T)


def test_T1_is_bit_identical_to_downsampled_hll():
    (batch,) = _batches(1, 40)
    keys = _keys(500)
    got = NestedReleaseHLL([batch], P, LN2).sample(keys)
    np.testing.assert_array_equal(got, DownsampledHLL(batch, P, LN2).sample(keys))


def _versions(states, T):
    return states.reshape(len(states), T, M)


def test_output_is_T_versions_side_by_side():
    states = NestedReleaseHLL(_batches(3, 10), P, LN2).sample(_keys(7))
    assert states.shape == (7, 3 * M)
    assert states.dtype == np.uint8


def test_last_version_is_single_shot_alg1b_of_union_under_same_key():
    batches = _batches(4, 12)
    keys = _keys(400)
    last = _versions(NestedReleaseHLL(batches, P, LN2).sample(keys), 4)[:, -1]
    np.testing.assert_array_equal(last, DownsampledHLL(np.concatenate(batches), P, LN2).sample(keys))


def test_each_version_is_registerwise_max_of_previous_and_batch_sketch():
    batches = _batches(3, 12)
    keys = _keys(300)
    versions = _versions(NestedReleaseHLL(batches, P, LN2).sample(keys), 3)
    np.testing.assert_array_equal(versions[:, 0], DownsampledHLL(batches[0], P, LN2).sample(keys))
    for t in range(1, 3):
        batch_sketch = DownsampledHLL(batches[t], P, LN2).sample(keys)
        np.testing.assert_array_equal(versions[:, t], np.maximum(versions[:, t - 1], batch_sketch))


def test_output_is_a_function_of_the_key_only():
    mech = NestedReleaseHLL(_batches(2, 20), P, LN2)
    keys = _keys(200)
    np.testing.assert_array_equal(mech.sample(keys), mech.sample(keys))
    np.testing.assert_array_equal(mech.sample(keys)[50:60], mech.sample(keys[50:60]))  # rows do not depend on other rows
    assert not np.array_equal(mech.sample(keys), mech.sample(_keys(200, seed=99)))


def test_first_T_minus_1_versions_equal_across_worlds_when_target_in_last_batch():
    T, b = 4, 16
    batches1 = _batches(T, b)
    target = np.array([12345678901234567], dtype=np.uint64)
    batches0 = batches1[:-1] + [np.concatenate([batches1[-1], target])]
    keys = _keys(2000)
    v0 = _versions(NestedReleaseHLL(batches0, P, LN2).sample(keys), T)
    v1 = _versions(NestedReleaseHLL(batches1, P, LN2).sample(keys), T)
    np.testing.assert_array_equal(v0[:, :-1], v1[:, :-1])
    assert not np.array_equal(v0[:, -1], v1[:, -1])  # the target enters the sketch under some keys
