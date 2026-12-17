"""Post-training quantization simulators (quantize -> dequantize), for testing
that sketches survive the precision changes used in serving."""
from __future__ import annotations

import ml_dtypes
import numpy as np

from .tensors import DictCheckpoint


def _rows(a: np.ndarray) -> np.ndarray:
    return a.reshape(-1, a.shape[-1]).astype(np.float32)


def bf16(a: np.ndarray) -> np.ndarray:
    return a.astype(ml_dtypes.bfloat16).astype(np.float32)


def fp8_e4m3(a: np.ndarray) -> np.ndarray:
    r = _rows(a)
    s = np.abs(r).max(axis=1, keepdims=True) / 448.0
    s[s == 0] = 1.0
    q = (r / s).astype(ml_dtypes.float8_e4m3fn).astype(np.float32) * s
    return q.reshape(a.shape)


def int4_sym(a: np.ndarray, group: int = 128) -> np.ndarray:
    r = _rows(a)
    n, d = r.shape
    g = group if d % group == 0 else d
    x = r.reshape(n, d // g, g)
    s = np.abs(x).max(axis=2, keepdims=True) / 7.0
    s[s == 0] = 1.0
    q = np.clip(np.rint(x / s), -8, 7) * s
    return q.reshape(a.shape)


def int4_asym(a: np.ndarray, group: int = 128) -> np.ndarray:
    r = _rows(a)
    n, d = r.shape
    g = group if d % group == 0 else d
    x = r.reshape(n, d // g, g)
    lo, hi = x.min(axis=2, keepdims=True), x.max(axis=2, keepdims=True)
    s = (hi - lo) / 15.0
    s[s == 0] = 1.0
    q = np.clip(np.rint((x - lo) / s), 0, 15) * s + lo
    return q.reshape(a.shape)


SCHEMES = {
    "bf16": bf16,
    "fp8_e4m3": fp8_e4m3,
    "int4_g128": lambda a: int4_sym(a, 128),
    "int4_g32": lambda a: int4_sym(a, 32),
    "int4_asym_g128": lambda a: int4_asym(a, 128),
}


def quantize(ckpt, scheme: str) -> DictCheckpoint:
    """Quantize every 2-D weight; 1-D tensors (norms, biases) go to bf16 as servers do."""
    f = SCHEMES[scheme]
    out = {}
    for n in ckpt.names():
        a = ckpt.f32(n)
        out[n] = f(a) if a.ndim == 2 else bf16(a)
    return DictCheckpoint(out, dict(ckpt.config))


class LazyView:
    """Read-through view of a checkpoint: optional per-tensor overrides and a
    quantize-dequantize transform applied on access. Nothing is held in memory,
    so 7B-scale checkpoints can be "served" in simulation on a small machine."""

    def __init__(self, ckpt, scheme: str | None = None, overrides: dict | None = None):
        self.ckpt, self.overrides = ckpt, overrides or {}
        self.f = SCHEMES[scheme] if scheme else None
        self.config = dict(ckpt.config)

    def names(self):
        return self.ckpt.names()

    def __contains__(self, n):
        return n in self.ckpt

    def shape(self, n):
        return self.ckpt.shape(n)

    def dtype(self, n):
        return "F32" if (self.f or n in self.overrides) else self.ckpt.dtype(n)

    def raw(self, n):
        return self.f32(n)

    def f32(self, n):
        a = self.overrides[n] if n in self.overrides else self.ckpt.f32(n)
        if self.f is None:
            return np.asarray(a, dtype=np.float32)
        return self.f(a) if a.ndim == 2 else bf16(a)
