"""Slot fingerprints.

Two kinds, with separate jobs (v0.1 used one hash for both, which cannot work):

* exact  -- 64-bit BLAKE3 of the slot vector as little-endian float32.
            Proves bit-level identity of the master checkpoint. Any precision
            change (BF16 -> FP8, INT4 ...) breaks it, by design.
* sketch -- quantization-robust: K signed random projections of the unit-norm
            slot vector, stored as int8 (K bytes), plus the vector norm as
            float16. Cosine between two sketches estimates the cosine between
            the slot vectors, so a re-quantized copy still matches while a
            swapped or re-trained slot does not.

The projection matrix is a Rademacher (+-1) matrix generated in 65,536-row
chunks from (seed, dim, chunk). Anyone can regenerate it from the manifest.
"""
from __future__ import annotations

import blake3
import numpy as np

CHUNK = 1 << 16
DEFAULT_SEED = 0xA1B0_4E00
DEFAULT_K = 32
SCALE = 32.0          # int8 step = 1/32 of one standard deviation


def exact_fp(m: np.ndarray) -> list[bytes]:
    """64-bit BLAKE3 per row of a (n, dim) float32 matrix."""
    m = np.ascontiguousarray(m, dtype="<f4")
    return [blake3.blake3(memoryview(row).cast("B")).digest(8) for row in m]     # no copy of the row


def _rademacher(seed: int, dim: int, chunk: int, rows: int, k: int, key: bytes | None = None) -> np.ndarray:
    # public sketch: 32-bit seed anyone can regenerate; keyed sketch: all 256 bits of a secret per-model seed
    entropy = [int.from_bytes(key[i:i + 4], "little") for i in range(0, len(key), 4)] if key else [seed & 0xFFFFFFFF]
    rng = np.random.default_rng(entropy + [dim, chunk])
    return (rng.integers(0, 2, size=(rows, k), dtype=np.int8) * 2 - 1).astype(np.float32)


def project(m: np.ndarray, seed: int = DEFAULT_SEED, k: int = DEFAULT_K, key: bytes | None = None) -> np.ndarray:
    """(n, dim) -> (n, k) raw projections (float64 accumulate for stability)."""
    n, dim = m.shape
    out = np.zeros((n, k), dtype=np.float64)
    for c, start in enumerate(range(0, dim, CHUNK)):
        stop = min(start + CHUNK, dim)
        r = _rademacher(seed, dim, c, stop - start, k, key)
        out += m[:, start:stop].astype(np.float32) @ r
    return out


BIG_ROW = 1 << 24      # rows longer than this get their norm in pieces (float16-stored result unchanged in practice)


def _all_finite(m: np.ndarray) -> bool:
    flat = m.reshape(-1)
    return all(np.isfinite(flat[a:a + BIG_ROW]).all() for a in range(0, flat.size, BIG_ROW))


def sketch(m: np.ndarray, seed: int = DEFAULT_SEED, k: int = DEFAULT_K,
           keys: tuple[bytes, ...] = (), norm32: bool = False) -> tuple[np.ndarray, ...]:
    """Returns (int8 sketches (n, k), float16 norms (n,)).

    Non-finite entries (e.g. a stored -inf attention mask constant) are sketched as 0, so the sketch stays
    defined and identical on every platform; the exact fingerprint still covers their bits."""
    if not _all_finite(m):
        m = np.where(np.isfinite(m), m, 0)
    if norm32 and m.shape[1] <= BIG_ROW:     # canonical sketches: float32 pairwise sum, no float64 copy
        norms = np.sqrt(np.square(m).sum(axis=1, dtype=np.float32)).astype(np.float64)
    elif m.shape[1] <= BIG_ROW:
        norms = np.linalg.norm(m.astype(np.float64), axis=1)
    else:                                   # one huge row (a whole-tensor slot such as an 8B embedding):
        ss = np.zeros(m.shape[0])           # accumulate in pieces instead of a float64 copy of the row
        for a in range(0, m.shape[1], BIG_ROW):
            c = m[:, a:a + BIG_ROW].astype(np.float64)
            ss += np.einsum("ij,ij->i", c, c)
        norms = np.sqrt(ss)
    safe = np.where(norms > 0, norms, 1.0)[:, None]
    q = np.clip(np.rint(project(m, seed, k) / safe * SCALE), -127, 127).astype(np.int8)
    if not keys:
        return q, norms.astype(np.float16)
    # keyed sketches share the norm and the cleaned matrix with the public one (one pass over the slot vectors)
    ks = tuple(np.clip(np.rint(project(m, seed, k, key) / safe * SCALE), -127, 127).astype(np.int8) for key in keys)
    return (q, norms.astype(np.float16)) + ks


def sketch_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine between int8 sketch arrays (n, k)."""
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    num = (a * b).sum(axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.where((a == b).all(axis=1), 1.0, 0.0))


def norm_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where((a > 0) & (b > 0), b / a, np.where(a == b, 1.0, np.inf))
    return r
