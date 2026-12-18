"""Merged projection tensors as separate tensors (dev21, ARCH1).

Some checkpoints store several projections in one tensor. This view splits them so the ordinary planners give one
slot per neuron, head and KV group, exactly as for the same model saved unmerged:

* GraniteMoE (granite-3.x-*-a*m): per layer `block_sparse_moe.input_linear.weight` [E, 2I, H] (gate rows 0..I-1, up
  rows I..2I-1, as transformers chunks them), `block_sparse_moe.output_linear.weight` [E, H, I] and the router
  `block_sparse_moe.router.layer.weight` [E, H]. Shown as the Mixtral layout
  `block_sparse_moe.experts.{e}.w1/w3/w2.weight` and `block_sparse_moe.gate.weight`.
* Phi-3 family: `self_attn.qkv_proj.weight` [(nh + 2 nkv) hd, H] (q, then k, then v) and `mlp.gate_up_proj.weight`
  [2I, H] (gate first, then up). Shown as `q_proj`, `k_proj`, `v_proj`, `gate_proj`, `up_proj`.

Only names and slicing change. The origin hash, weight bytes and dtypes are those of the stored tensors.
"""
from __future__ import annotations

import re

import numpy as np

GRANITE_IN = re.compile(r"^(?P<p>.*\.block_sparse_moe)\.input_linear\.weight$")
GRANITE_OUT = re.compile(r"^(?P<p>.*\.block_sparse_moe)\.output_linear\.weight$")
GRANITE_ROUTER = re.compile(r"^(?P<p>.*\.block_sparse_moe)\.router\.layer\.weight$")
PHI_QKV = re.compile(r"^(?P<p>.*\.self_attn)\.qkv_proj\.(?P<s>weight|bias)$")
PHI_GU = re.compile(r"^(?P<p>.*\.mlp)\.gate_up_proj\.(?P<s>weight|bias)$")


def is_merged(names) -> bool:
    return any(r.match(n) for n in names for r in (GRANITE_IN, PHI_QKV, PHI_GU))


def _cfg(c: dict) -> dict:
    return {**(c.get("text_config") or {}), **{k: v for k, v in c.items() if k != "text_config"}}


class MergedView:
    def __init__(self, ck):
        self.ck = ck
        self.config, self.root = dict(getattr(ck, "config", {}) or {}), getattr(ck, "root", None)
        cfg = _cfg(self.config)
        self._v: dict[str, tuple] = {}          # virtual name -> (stored name, expert or None, row/col slice, axis, shape)
        hidden = set()
        for n in ck.names():
            sh = tuple(ck.shape(n))
            if m := GRANITE_IN.match(n):
                E, I2, H = sh
                for e in range(E):
                    b = f"{m.group('p')}.experts.{e}"
                    self._v[f"{b}.w1.weight"] = (n, e, slice(0, I2 // 2), 0, (I2 // 2, H))
                    self._v[f"{b}.w3.weight"] = (n, e, slice(I2 // 2, I2), 0, (I2 // 2, H))
                hidden.add(n)
            elif m := GRANITE_OUT.match(n):
                E, H, I = sh
                for e in range(E):
                    self._v[f"{m.group('p')}.experts.{e}.w2.weight"] = (n, e, slice(None), 0, (H, I))
                hidden.add(n)
            elif m := GRANITE_ROUTER.match(n):
                self._v[f"{m.group('p')}.gate.weight"] = (n, None, slice(None), 0, sh)
                hidden.add(n)
            elif m := PHI_QKV.match(n):
                nh = cfg.get("num_attention_heads")
                nkv = cfg.get("num_key_value_heads") or nh
                hd = cfg.get("head_dim") or (cfg["hidden_size"] // nh)
                q, k = nh * hd, nkv * hd
                if sh[0] != q + 2 * k:
                    raise ValueError(f"{n}: {sh[0]} rows, config says q {q} + k {k} + v {k}")
                rest = sh[1:]
                for proj, a, b in (("q_proj", 0, q), ("k_proj", q, q + k), ("v_proj", q + k, q + 2 * k)):
                    self._v[f"{m.group('p')}.{proj}.{m.group('s')}"] = (n, None, slice(a, b), 0, (b - a,) + rest)
                hidden.add(n)
            elif m := PHI_GU.match(n):
                half = sh[0] // 2
                rest = sh[1:]
                for proj, a, b in (("gate_proj", 0, half), ("up_proj", half, 2 * half)):
                    self._v[f"{m.group('p')}.{proj}.{m.group('s')}"] = (n, None, slice(a, b), 0, (b - a,) + rest)
                hidden.add(n)
        self._hidden = hidden
        self._names = sorted([n for n in ck.names() if n not in hidden] + list(self._v))
        self._cache: dict = {}

    def names(self):
        return self._names

    def __contains__(self, n):
        return n in self._v or (n not in self._hidden and n in self.ck)

    def derived(self):
        return self.ck.derived() if hasattr(self.ck, "derived") else []

    def shape(self, n):
        return self._v[n][4] if n in self._v else self.ck.shape(n)

    def dtype(self, n):
        return self.ck.dtype(self._v[n][0]) if n in self._v else self.ck.dtype(n)

    def _stored(self, name: str, e):
        key = (name, e)
        if key in self._cache:
            return self._cache[key]
        if e is not None:
            raw = self.ck.raw(name) if hasattr(self.ck, "raw") else self.ck.f32(name)
            a = np.asarray(raw[e], dtype=np.float32)
        else:
            a = self.ck.f32(name)
        if len(self._cache) >= 3:              # gate/up of one expert, its down: a few entries suffice
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = a
        return a

    def f32(self, n):
        if n not in self._v:
            return self.ck.f32(n)
        name, e, sl, _, _ = self._v[n]
        return np.ascontiguousarray(self._stored(name, e)[sl])

    def raw(self, n):
        return self.f32(n) if n in self._v else self.ck.raw(n)

    def tensor_bytes(self, n):
        return self.ck.tensor_bytes(n)

    def origin_hash(self) -> str:
        return self.ck.origin_hash()

    def weight_bytes(self) -> int:
        return self.ck.weight_bytes()
