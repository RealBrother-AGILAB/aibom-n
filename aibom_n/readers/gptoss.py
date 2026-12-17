"""gpt-oss fused experts as per-expert tensors (GOSS1).

gpt-oss stores each layer's experts fused: `mlp.experts.gate_up_proj` [E, H, 2I] with gate and up interleaved on the
last axis (gate = [..., 0::2], up = [..., 1::2], as in transformers GptOssExperts), `gate_up_proj_bias` [E, 2I],
`down_proj` [E, I, H], `down_proj_bias` [E, H]. This view shows them as

    mlp.experts.{e}.gate_proj.weight [I, H]   mlp.experts.{e}.gate_proj.bias [I]
    mlp.experts.{e}.up_proj.weight   [I, H]   mlp.experts.{e}.up_proj.bias   [I]
    mlp.experts.{e}.down_proj.weight [H, I]   mlp.experts.{e}.down_proj.bias [H]

so the MoE planner gives one FFN slot per expert neuron. It wraps either the BF16 fused checkpoint or the MXFP4 reader
(which already exposes the fused tensors in the BF16 layout), so both read the same.
"""
from __future__ import annotations

import re

import numpy as np

FUSED = re.compile(r"^(?P<p>.*\.mlp\.experts)\.(?P<t>gate_up_proj|gate_up_proj_bias|down_proj|down_proj_bias)$")


def is_fused(names) -> bool:
    return any(FUSED.match(n) for n in names)


class GptOssExperts:
    def __init__(self, ck):
        self.ck = ck
        self.config, self.root = dict(getattr(ck, "config", {}) or {}), getattr(ck, "root", None)
        self._v: dict[str, tuple] = {}             # virtual name -> (fused name, expert, kind, shape)
        hidden = []
        for n in ck.names():
            m = FUSED.match(n)
            if not m:
                continue
            hidden.append(n)
            p, t = m.group("p"), m.group("t")
            sh = tuple(ck.shape(n))
            for e in range(sh[0]):
                b = f"{p}.{e}"
                if t == "gate_up_proj":
                    H, I2 = sh[1], sh[2]
                    self._v[f"{b}.gate_proj.weight"] = (n, e, "gate", (I2 // 2, H))
                    self._v[f"{b}.up_proj.weight"] = (n, e, "up", (I2 // 2, H))
                elif t == "gate_up_proj_bias":
                    self._v[f"{b}.gate_proj.bias"] = (n, e, "gate_b", (sh[1] // 2,))
                    self._v[f"{b}.up_proj.bias"] = (n, e, "up_b", (sh[1] // 2,))
                elif t == "down_proj":
                    self._v[f"{b}.down_proj.weight"] = (n, e, "down", (sh[2], sh[1]))
                else:
                    self._v[f"{b}.down_proj.bias"] = (n, e, "down_b", (sh[1],))
        self._hidden = set(hidden)
        self._names = sorted([n for n in ck.names() if n not in self._hidden] + list(self._v))
        self._cache: dict = {}

    def names(self):
        return self._names

    def __contains__(self, n):
        return n in self._v or (n not in self._hidden and n in self.ck)

    def derived(self):
        return self.ck.derived() if hasattr(self.ck, "derived") else []

    def shape(self, n):
        return self._v[n][3] if n in self._v else self.ck.shape(n)

    def dtype(self, n):
        return self.ck.dtype(self._v[n][0]) if n in self._v else self.ck.dtype(n)

    def _expert(self, fused: str, e: int) -> np.ndarray:
        if (fused, e) in self._cache:
            return self._cache[(fused, e)]
        if hasattr(self.ck, "expert") and fused in getattr(self.ck, "_q", {}):
            a = self.ck.expert(fused, e)                              # MXFP4: one expert dequantized
        else:
            a = np.asarray(self.ck.raw(fused)[e], dtype=np.float32)   # BF16 / F32: slice of the memmap
        if len(self._cache) >= 4:                 # gate/up weight, their bias, down: a few entries suffice
            self._cache.pop(next(iter(self._cache)))
        self._cache[(fused, e)] = a
        return a

    def f32(self, n):
        if n not in self._v:
            return self.ck.f32(n)
        fused, e, kind, _ = self._v[n]
        a = self._expert(fused, e)
        if kind == "gate":
            return np.ascontiguousarray(a[:, 0::2].T)
        if kind == "up":
            return np.ascontiguousarray(a[:, 1::2].T)
        if kind == "down":
            return np.ascontiguousarray(a.T)
        if kind == "gate_b":
            return np.ascontiguousarray(a[0::2])
        if kind == "up_b":
            return np.ascontiguousarray(a[1::2])
        return np.ascontiguousarray(a)

    def raw(self, n):
        return self.f32(n)

    def origin_hash(self) -> str:
        return self.ck.origin_hash()

    def weight_bytes(self) -> int:
        return self.ck.weight_bytes()
