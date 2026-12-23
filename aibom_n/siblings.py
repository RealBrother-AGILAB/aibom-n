"""Is one slot off while its siblings are fine? (dev30, SEC3)

A sketch mixes every part of a slot vector into 32 numbers. The fixed match rule (cosine 0.80, norm within 15%) has to
leave room for coarse quantization, and that room is wide enough for a neuron whose output weights were set to zero:
on real models up to half of such neurons passed as the recorded slot. Quantization, however, treats the neurons of a
layer alike. So a slot of a quantized copy is compared with its siblings (same unit type, layer and block): how far
the others moved shows what the precision explains.

d = 1 - cosine, l = ln(norm ratio), both from the canonical sketch when the ledger has one (there the read and write
sides of a neuron weigh the same), otherwise from the plain one. m and l0 are the group medians.

* same:     d <= clip(8 m, 0.005, 0.06)  and |l - l0| <= 0.075
* altered:  d >  clip(25 m, 0.02, 0.20)  or  |l - l0| >  0.15
* between:  cannot be told from the ledger alone; compare with the base weights. verify also puts a slot here when the
            canonical sketch says altered but the plain one says same: the part that is off was a negligible share of it
* m > 0.01: the copy is quantized too coarsely for this test, the fixed rule stands alone

The numbers were set on four real models under eleven quantizations and checked on other layers.
What it does not see: small edits, an output scaled by less than about a third, and a change made to half a layer at once.
"""
from __future__ import annotations

import numpy as np

SOFT, SOFT_MIN, SOFT_MAX, SOFT_NORM = 8.0, 0.005, 0.06, 0.075
HARD, HARD_MIN, HARD_MAX, HARD_NORM = 25.0, 0.02, 0.20, 0.15
COARSE = 0.01           # group median of d above this: too coarse
SMALL = 8               # groups with fewer slots take the medians of their unit type


def group_median(x: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Median of x over the slots that share a key, for every slot."""
    out = np.zeros(len(x))
    order = np.argsort(keys, kind="stable")
    for grp in np.split(order, np.flatnonzero(np.diff(keys[order])) + 1):
        if len(grp):
            out[grp] = np.median(x[grp])
    return out


def limits(d: np.ndarray, l: np.ndarray, keys: np.ndarray) -> tuple:
    """(soft limit on d, hard limit on d, middle of l, too coarse) for every slot; keys = uid >> 32."""
    d, l = _clean(d, l)
    m, l0 = group_median(d, keys), group_median(l, keys)
    _, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    small, types = cnt[inv] < SMALL, keys >> 28
    for t in np.unique(types[small]):
        sel = types == t
        m[sel & small], l0[sel & small] = np.median(d[sel]), np.median(l[sel])
    return np.clip(SOFT * m, SOFT_MIN, SOFT_MAX), np.clip(HARD * m, HARD_MIN, HARD_MAX), l0, m > COARSE


def judge(d: np.ndarray, l: np.ndarray, lim: tuple) -> tuple[np.ndarray, np.ndarray]:
    """(same, altered) under limits(); a slot that is neither cannot be told from the ledger alone."""
    d, l = _clean(d, l)
    soft, hard, l0, _ = lim
    off = np.abs(l - l0)
    return (d <= soft) & (off <= SOFT_NORM), (d > hard) | (off > HARD_NORM)


def _clean(d, l):
    return np.asarray(d, np.float64), np.nan_to_num(np.asarray(l, np.float64), nan=1e9, posinf=1e9, neginf=-1e9)


def compare(d: np.ndarray, l: np.ndarray, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(same, altered, too coarse) for slots judged among themselves."""
    lim = limits(d, l, keys)
    return (*judge(d, l, lim), lim[3])
