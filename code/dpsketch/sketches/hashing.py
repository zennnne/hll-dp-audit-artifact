"""Vectorised hashing on numpy — turns uint64 keys into random-looking bits (models a random oracle)"""

import hashlib

import numpy as np

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)


def splitmix64(x):
    """splitmix64 (Steele et al. 2014) element-wise · uint64 → uint64 · wraps around 2⁶⁴ on purpose"""
    return _splitmix64_inplace(np.array(x, dtype=np.uint64))[()]  # [()] returns a scalar for scalar input


def _splitmix64_inplace(z):
    # in-place to save temporaries — the mixer is the main cost of building a sketch
    z += _GOLDEN
    z ^= z >> np.uint64(30)
    z *= _M1
    z ^= z >> np.uint64(27)
    z *= _M2
    z ^= z >> np.uint64(31)
    return z


def keyed_mix(x, key):
    """h_key(x) = splitmix64(splitmix64(x ⊕ key) ⊕ key) — keyed 64-bit mixer · broadcasts like numpy

    key = per-trial secret hash seed · the key enters twice: with one round, h_key(x) = f(x ⊕ key), so every key's hash
    is just a domain shift of one f (XOR differences between items are fixed) · the second round adds the key after the nonlinear f
    Not cryptographic — audit data is not crafted, so this models Dickens's random oracle · cross-checked against BLAKE2b separately
    """
    key = np.asarray(key, dtype=np.uint64)
    z = _splitmix64_inplace(np.bitwise_xor(np.asarray(x, dtype=np.uint64), key))
    z ^= key
    return _splitmix64_inplace(z)


def blake2b_hash(x, key):
    """h_key(x) via keyed BLAKE2b (hashlib) — alternative backend, only for cross-checking `keyed_mix`

    key = 8 little-endian bytes of the uint64 key · message = 8 little-endian bytes of x · digest_size=8
    → digest read as little-endian uint64 · hashlib cannot vectorise, so this loops in Python
    one element at a time, ~microseconds per hash — only for small comparisons, never for the full audit grid
    The key is 64 bits like `keyed_mix` because the mechanism seam supplies one 64-bit key per trial whichever
    backend is used (same entropy per trial on both sides)
    """
    x, key = np.broadcast_arrays(np.asarray(x, dtype=np.uint64), np.asarray(key, dtype=np.uint64))
    out = np.empty(x.shape, dtype=np.uint64)
    flat_x, flat_key, flat_out = x.ravel(), key.ravel(), out.ravel()
    for i in range(flat_x.size):
        key_bytes = int(flat_key[i]).to_bytes(8, "little")
        msg_bytes = int(flat_x[i]).to_bytes(8, "little")
        digest = hashlib.blake2b(msg_bytes, key=key_bytes, digest_size=8).digest()
        flat_out[i] = int.from_bytes(digest, "little")
    return out[()]


def to_unit_interval(h):
    """uint64 → float in [0, 1) from the top 53 bits (full float64 resolution)"""
    return (np.asarray(h, dtype=np.uint64) >> np.uint64(11)).astype(np.float64) * 2.0**-53
