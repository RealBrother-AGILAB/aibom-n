"""Architecture adapters: map checkpoint tensors to AIBOM-N slots.

Each adapter emits SlotGroups. A group is a batch of slots with the same shape:
slot i of the group is the concatenation of fixed-width row/column bands taken
from one or more tensors. This keeps extraction vectorised (one matrix per group).

Supported layouts (v0.2): Llama family (Llama, Mistral, Qwen2, SmolLM, OLMo2),
MoE with per-expert MLPs (OLMoE, Qwen2-MoE, Mixtral), GPT-NeoX (Pythia).
dev21 (ARCH1): any `<prefix>.layers.N` prefix (e.g. Qwen3.5 `model.language_model.layers.N`), attention with a
per-head output gate (q_proj rows = 2 x heads x head_dim, Qwen3-Next / Qwen3.5), the Qwen2-MoE shared expert (one
FFN group in block 0xFFFF), config fields under text_config, and merged tensors (GraniteMoE, Phi-3) through
readers.merged.MergedView.
Every tensor not claimed by a slot falls back to a TENSOR slot, so a ledger
always covers 100% of parameters.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .slots import DENSE_BLOCK, GLOBAL_LAYER, SlotId, UnitType
from .tensors import Checkpoint


@dataclass(frozen=True)
class Part:
    name: str
    axis: int    # 0 = rows, 1 = columns
    width: int   # rows/cols per slot


@dataclass
class SlotGroup:
    unit_type: UnitType
    layer: int
    slot_ids: list[SlotId]
    parts: list[Part]

    @property
    def count(self) -> int:
        return len(self.slot_ids)

    def matrix(self, ckpt: Checkpoint) -> np.ndarray:
        """(count, dim) float32 matrix; row i is slot i's canonical vector."""
        n = self.count
        if self.unit_type == UnitType.TENSOR:
            return np.ascontiguousarray(ckpt.f32(self.parts[0].name).reshape(1, -1), dtype=np.float32)
        cols = []
        for p in self.parts:
            a = ckpt.f32(p.name)
            if a.ndim == 1:
                if a.shape[0] != n * p.width:
                    raise ValueError(f"{p.name}: {a.shape} does not split into {n}x{p.width}")
                cols.append(a.reshape(n, p.width))
            elif p.axis == 0:
                if a.shape[0] != n * p.width:
                    raise ValueError(f"{p.name}: {a.shape} rows do not split into {n}x{p.width}")
                cols.append(a.reshape(n, p.width * a.shape[1]))
            else:
                if a.shape[1] != n * p.width:
                    raise ValueError(f"{p.name}: {a.shape} cols do not split into {n}x{p.width}")
                cols.append(a.reshape(a.shape[0], n, p.width).transpose(1, 0, 2).reshape(n, -1))
        return np.ascontiguousarray(np.concatenate(cols, axis=1), dtype=np.float32)

    def part_spans(self, ckpt) -> list[tuple[Part, int, int]]:
        """(part, start, stop) column span of each part inside a slot vector."""
        spans, off = [], 0
        for p in self.parts:
            shape = ckpt.shape(p.name)
            if self.unit_type == UnitType.TENSOR:
                w = int(np.prod(shape))
            elif len(shape) == 1:
                w = p.width
            elif p.axis == 0:
                w = p.width * shape[1]
            else:
                w = p.width * shape[0]
            spans.append((p, off, off + w))
            off += w
        return spans

    def write_matrix(self, ckpt_tensors: dict[str, np.ndarray], m: np.ndarray) -> None:
        """Inverse of matrix(): scatter slot rows back into float32 tensors (in place)."""
        n, off = self.count, 0
        if self.unit_type == UnitType.TENSOR:
            a = ckpt_tensors[self.parts[0].name]
            a[...] = m.reshape(a.shape)
            return
        for p in self.parts:
            a = ckpt_tensors[p.name]
            if a.ndim == 1:
                w = p.width
                a[:] = m[:, off:off + w].reshape(-1)
            elif p.axis == 0:
                w = p.width * a.shape[1]
                a[:] = m[:, off:off + w].reshape(n * p.width, a.shape[1])
            else:
                w = p.width * a.shape[0]
                blk = m[:, off:off + w].reshape(n, a.shape[0], p.width).transpose(1, 0, 2)
                a[:] = blk.reshape(a.shape[0], n * p.width)
            off += w


@dataclass
class Plan:
    architecture: str
    groups: list[SlotGroup] = field(default_factory=list)

    def slot_ids(self) -> list[SlotId]:
        return [s for g in self.groups for s in g.slot_ids]

    def counts(self) -> dict[str, int]:
        c: dict[str, int] = defaultdict(int)
        for g in self.groups:
            c[g.unit_type.short] += g.count
        return dict(c)


_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")


_PREFIXES = ("model.layers", "model.language_model.layers", "language_model.model.layers",
             "model.text_model.layers", "transformer.layers")


def _prefix(nameset: set[str], layer: int) -> str:
    """`<prefix>.layers.N` of the decoder layer N (the main stack; side stacks such as Qwen3.5 mtp.layers stay
    TENSOR slots)."""
    for pre in _PREFIXES:
        head = f"{pre}.{layer}."
        if any(n.startswith(head) for n in nameset):
            return f"{pre}.{layer}"
    return f"model.layers.{layer}"


def _layer_of(name: str) -> int:
    m = _LAYER_RE.search(name)
    return int(m.group(1)) if m else GLOBAL_LAYER


def _ids(t: UnitType, layer: int, n: int, block: int = DENSE_BLOCK) -> list[SlotId]:
    return [SlotId(t, layer, block, i) for i in range(n)]


def _with_bias(ckpt: Checkpoint, weight: str, width: int) -> list[Part]:
    parts = [Part(weight, 0, width)]
    b = weight[: -len(".weight")] + ".bias"
    if b in ckpt:
        parts.append(Part(b, 0, width))
    return parts


def text_config(cfg: dict) -> dict:
    """Multimodal configs keep the language model's fields under text_config."""
    return {**(cfg.get("text_config") or {}), **{k: v for k, v in cfg.items() if k != "text_config"}}


def _heads(cfg: dict, hidden: int) -> tuple[int, int, int]:
    nh = cfg.get("num_attention_heads")
    nkv = cfg.get("num_key_value_heads") or nh
    hd = cfg.get("head_dim") or (hidden // nh if nh else None)
    if not nh or not hd:
        raise ValueError("config.json needs num_attention_heads (and head_dim if non-standard)")
    return nh, nkv, hd


def _plan_llama_attn(ckpt: Checkpoint, prefix: str, layer: int, cfg: dict) -> list[SlotGroup]:
    q = f"{prefix}.self_attn.q_proj.weight"
    hidden = ckpt.shape(q)[1]
    nh, nkv, hd = _heads(cfg, hidden)
    qw = hd
    if ckpt.shape(q)[0] == 2 * nh * hd:     # per-head output gate stored after each head's query (Qwen3-Next/3.5)
        qw = 2 * hd
    head_parts = _with_bias(ckpt, q, qw) + [Part(f"{prefix}.self_attn.o_proj.weight", 1, hd)]
    sinks = f"{prefix}.self_attn.sinks"                 # gpt-oss: one attention-sink logit per query head
    if sinks in ckpt and tuple(ckpt.shape(sinks)) == (nh,):
        head_parts.append(Part(sinks, 0, 1))
    groups = [SlotGroup(UnitType.ATTN_HEAD, layer, _ids(UnitType.ATTN_HEAD, layer, nh), head_parts)]
    kv_parts = (_with_bias(ckpt, f"{prefix}.self_attn.k_proj.weight", hd)
                + _with_bias(ckpt, f"{prefix}.self_attn.v_proj.weight", hd))
    groups.append(SlotGroup(UnitType.PROJ_ROW, layer, _ids(UnitType.PROJ_ROW, layer, nkv), kv_parts))
    return groups


def _ffn_group(ckpt: Checkpoint, layer: int, gate: str | None, up: str, down: str,
               block: int = DENSE_BLOCK) -> SlotGroup:
    n = ckpt.shape(up)[0]
    parts: list[Part] = []
    if gate:
        parts += _with_bias(ckpt, gate, 1)
    parts += _with_bias(ckpt, up, 1)
    parts.append(Part(down, 1, 1))
    return SlotGroup(UnitType.FFN_NEURON, layer, _ids(UnitType.FFN_NEURON, layer, n, block), parts)


def _router_group(ckpt: Checkpoint, layer: int, name: str) -> SlotGroup:
    ne = ckpt.shape(name)[0]
    ids = [SlotId(UnitType.ROUTER_ROW, layer, e, 0) for e in range(ne)]
    return SlotGroup(UnitType.ROUTER_ROW, layer, ids, _with_bias(ckpt, name, 1))


def plan(ckpt: Checkpoint) -> Plan:
    names = ckpt.names()
    cfg = text_config(ckpt.config)
    nameset = set(names)
    groups: list[SlotGroup] = []

    neox = any(".attention.query_key_value.weight" in n for n in names)
    arch = "gpt_neox" if neox else "llama"

    layers = sorted({_layer_of(n) for n in names} - {GLOBAL_LAYER})
    for L in layers:
        if neox:
            p = f"gpt_neox.layers.{L}"
            qkv = f"{p}.attention.query_key_value.weight"
            hidden = ckpt.shape(qkv)[1]
            nh, _, hd = _heads(cfg, hidden)
            groups.append(SlotGroup(UnitType.ATTN_HEAD, L, _ids(UnitType.ATTN_HEAD, L, nh),
                                    _with_bias(ckpt, qkv, 3 * hd) + [Part(f"{p}.attention.dense.weight", 1, hd)]))
            groups.append(_ffn_group(ckpt, L, None, f"{p}.mlp.dense_h_to_4h.weight",
                                     f"{p}.mlp.dense_4h_to_h.weight"))
            continue

        p = _prefix(nameset, L)
        if f"{p}.self_attn.q_proj.weight" in nameset:
            groups += _plan_llama_attn(ckpt, p, L, cfg)
        if f"{p}.mlp.gate_proj.weight" in nameset:
            groups.append(_ffn_group(ckpt, L, f"{p}.mlp.gate_proj.weight",
                                     f"{p}.mlp.up_proj.weight", f"{p}.mlp.down_proj.weight"))
            continue
        # MoE: OLMoE / Qwen2-MoE style
        experts = sorted({int(m.group(1)) for n in names
                          if (m := re.match(rf"{re.escape(p)}\.mlp\.experts\.(\d+)\.", n))})
        if experts:
            arch = "moe"
            for e in experts:
                ep = f"{p}.mlp.experts.{e}"
                groups.append(_ffn_group(ckpt, L, f"{ep}.gate_proj.weight", f"{ep}.up_proj.weight",
                                         f"{ep}.down_proj.weight", block=e))
            for rn in (f"{p}.mlp.gate.weight", f"{p}.mlp.router.weight"):     # OLMoE / Qwen-MoE, gpt-oss
                if rn in nameset:
                    groups.append(_router_group(ckpt, L, rn))
            sp = f"{p}.mlp.shared_expert"             # Qwen2-MoE: always-on shared expert, block 0xFFFF (dev21)
            if f"{sp}.up_proj.weight" in nameset:
                groups.append(_ffn_group(ckpt, L, f"{sp}.gate_proj.weight", f"{sp}.up_proj.weight",
                                         f"{sp}.down_proj.weight"))
            continue
        # Mixtral style
        experts = sorted({int(m.group(1)) for n in names
                          if (m := re.match(rf"{re.escape(p)}\.block_sparse_moe\.experts\.(\d+)\.", n))})
        if experts:
            arch = "moe"
            for e in experts:
                ep = f"{p}.block_sparse_moe.experts.{e}"
                groups.append(_ffn_group(ckpt, L, f"{ep}.w1.weight", f"{ep}.w3.weight",
                                         f"{ep}.w2.weight", block=e))
            groups.append(_router_group(ckpt, L, f"{p}.block_sparse_moe.gate.weight"))

    claimed = {part.name for g in groups for part in g.parts}
    leftovers: dict[int, list[str]] = defaultdict(list)
    for n in names:
        if n not in claimed:
            leftovers[_layer_of(n)].append(n)
    for L, ns in sorted(leftovers.items()):
        for i, n in enumerate(sorted(ns)):
            size = int(np.prod(ckpt.shape(n))) if ckpt.shape(n) else 1
            groups.append(SlotGroup(UnitType.TENSOR, L, [SlotId(UnitType.TENSOR, L, DENSE_BLOCK, i)],
                                    [Part(n, 0, size)]))
    if not any(g.unit_type != UnitType.TENSOR for g in groups):
        arch = "generic"
    return Plan(arch, groups)


def tensor_slot_names(p: Plan) -> dict[int, str]:
    """slot_uid -> tensor name, for TENSOR slots (used in reports)."""
    return {g.slot_ids[0].uid: g.parts[0].name for g in p.groups if g.unit_type == UnitType.TENSOR}
