"""Canonical slot vectors (canonical v1): invariant to scale folding.

Activation-aware quantizers (AWQ and llama.cpp quants built from AWQ-scaled weights) rewrite a model
without changing what it computes:

* input-channel folding: a norm weight g becomes g / s and every linear that reads it becomes W diag(s),
  so W diag(g) is unchanged;
* up -> down folding: up_proj row i is divided by s_i and down_proj column i multiplied by s_i;
* v -> o folding (multi-head models): v_proj row j divided by s_j, o_proj column j multiplied by s_j.

The canonical vector undoes all three so that a folded release sketches like its master:

1. rows that read the residual stream through a norm (q, k, v, gate, up, router) are multiplied
   element-wise by that norm's weight;
2. per FFN neuron, the up part (row + bias) and the down column are rescaled to equal norm;
3. every o_proj column and every v row (with its bias) is scaled to unit norm;
4. the norm tensors consumed by those linears become a constant vector: their content now lives in
   the consumers.

Everything else is left as it is.

dev21 (ARCH1) norm schemes (norm_scheme):

* zero-centred norms (Gemma 1-3, Qwen3-Next, Qwen3.5) store gamma with the model computing x * (1 + gamma); the
  folding then acts on 1 + gamma, so step 1 multiplies by 1 + gamma;
* Gemma 2/3 put `pre_feedforward_layernorm` in front of the MLP (`post_attention_layernorm` normalises the
  attention output instead), so that is the FFN-side norm folded in steps 1 and 4;
* post-norm models (OLMo-2: norms after attention and MLP, no input norm) have no norm in front of the linears to fold
  into: the canonical form is switched off and the manifest records why. Norms inside the canonical form and of the canonical vector are taken
in float32 (dev14; dev13 used float64): the sketch is compared by cosine, so ledgers of either stay readable. The canonical sketch is an extra column (sketch_c, norm_c); the exact
fingerprint and the plain sketch are unchanged.
"""
from __future__ import annotations

import re

import numpy as np

from .arch import SlotGroup
from .slots import UnitType

VERSION = 1

ZERO_CENTRED = {"gemma", "gemma2", "gemma3", "gemma3_text", "qwen3_next", "qwen3_5", "qwen3_5_text",
                "qwen3_5_moe", "qwen3_5_moe_text"}
POST_NORM = {"olmo2", "olmo3"}
def norm_scheme(ckpt) -> dict:
    """{"offset": 0.0 or 1.0, "ffn_norm": suffix, "off": None or reason} for this checkpoint (cached on it)."""
    cached = getattr(ckpt, "_aibom_norm_scheme", None)
    if cached is not None:
        return cached
    cfg = getattr(ckpt, "config", {}) or {}
    mt = ((cfg.get("text_config") or {}).get("model_type") or cfg.get("model_type") or "").lower()
    names = ckpt.names()
    has_in = any(n.endswith(".input_layernorm.weight") for n in names)
    has_pre_ffn = any(n.endswith(".pre_feedforward_layernorm.weight") for n in names)
    has_post_ffn = any(n.endswith(".post_feedforward_layernorm.weight") for n in names)
    off = None
    if mt in POST_NORM or (not has_in and has_post_ffn and not has_pre_ffn):
        off = f"post-norm layout ({mt or 'no input norm'}): no norm in front of the linears to fold"
    sch = {"offset": 1.0 if (mt in ZERO_CENTRED or mt.startswith("gemma")) else 0.0,
           "ffn_norm": "pre_feedforward_layernorm" if has_pre_ffn else "post_attention_layernorm",
           "off": off, "model_type": mt}
    try:
        ckpt._aibom_norm_scheme = sch
    except AttributeError:      # objects with __slots__: recompute each time
        pass
    return sch


def _folded(name: str, sch: dict) -> bool:
    return bool(re.search(rf"\.layers\.\d+\.(input_layernorm|{sch['ffn_norm']})\.(weight|bias)$", name))


def _norm_names(name: str, sch: dict | None = None) -> tuple[str, str]:
    """(attention-input norm, ffn-input norm) weight names for the layer that owns tensor `name`."""
    m = re.search(r"^(.*\.layers\.\d+)\.", name)
    if not m:
        return "", ""
    p = m.group(1)
    return f"{p}.input_layernorm.weight", f"{p}.{(sch or {}).get('ffn_norm', 'post_attention_layernorm')}.weight"


def _gamma(ckpt, name: str, width: int, offset: float = 0.0) -> np.ndarray | None:
    if not name or name not in ckpt:
        return None
    g = ckpt.f32(name).reshape(-1)
    if g.shape[0] != width:
        return None
    return g + np.float32(offset) if offset else g


def _sq_rows(x: np.ndarray) -> np.ndarray:
    """Row sums of squares in float32 (pairwise summation); the balancing factors only need ~1e-6."""
    return np.square(x).sum(axis=1, dtype=np.float32)


def _is_bias(name: str) -> bool:
    return name.endswith(".bias")


def canonical_matrix(g: SlotGroup, m: np.ndarray, ckpt) -> np.ndarray:
    """Canonical v1 form of a group's slot matrix (returns m itself when nothing applies)."""
    sch = norm_scheme(ckpt)
    if sch["off"]:
        return m
    if g.unit_type == UnitType.TENSOR:
        if _folded(g.parts[0].name, sch):
            return np.ones_like(m)
        return m
    if g.unit_type not in (UnitType.FFN_NEURON, UnitType.ATTN_HEAD, UnitType.PROJ_ROW, UnitType.ROUTER_ROW):
        return m
    n = m.shape[0]
    spans = g.part_spans(ckpt)
    attn_norm, ffn_norm = _norm_names(spans[0][0].name, sch)
    gamma_name = attn_norm if g.unit_type in (UnitType.ATTN_HEAD, UnitType.PROJ_ROW) else ffn_norm
    c = m.astype(np.float32, copy=True)

    # 1. rows reading the residual stream: W diag(g)
    for p, a, b in spans:
        shape = ckpt.shape(p.name)
        if p.axis == 0 and len(shape) == 2 and not _is_bias(p.name):
            gam = _gamma(ckpt, gamma_name, shape[1], sch["offset"])
            if gam is not None:
                blk = c[:, a:b].reshape(n, p.width, shape[1])
                blk *= gam[None, None, :]
                c[:, a:b] = blk.reshape(n, -1)

    if g.unit_type == UnitType.FFN_NEURON:
        # 2. balance the up part against the down column (invariant to up -> down folding)
        rows = [(p, a, b) for p, a, b in spans if p.axis == 0 and len(ckpt.shape(p.name)) == 2]
        down = [(p, a, b) for p, a, b in spans if p.axis == 1]
        if rows and down:
            up = rows[-1]
            up_spans = [(a, b) for p, a, b in spans
                        if p.name == up[0].name or p.name == up[0].name[: -len(".weight")] + ".bias"]
            un = np.sqrt(sum(_sq_rows(c[:, a:b]) for a, b in up_spans))
            _, da, db = down[0]
            dn = np.sqrt(_sq_rows(c[:, da:db]))
            ok = (un > 0) & (dn > 0)
            f = np.where(ok, np.sqrt(np.where(ok, dn, 1.0) / np.where(ok, un, 1.0)), 1.0).astype(np.float32)
            for a, b in up_spans:
                c[:, a:b] *= f[:, None]
            c[:, da:db] /= f[:, None]

    if g.unit_type == UnitType.ATTN_HEAD:
        # 3a. every o_proj column to unit norm (invariant to v -> o folding)
        for p, a, b in spans:
            shape = ckpt.shape(p.name)
            if p.axis == 1 and len(shape) == 2:
                blk = c[:, a:b].reshape(n, shape[0], p.width)
                nr = np.sqrt(np.square(blk).sum(axis=1, keepdims=True, dtype=np.float32))
                blk /= np.where(nr > 0, nr, 1.0).astype(np.float32)
                c[:, a:b] = blk.reshape(n, -1)

    if g.unit_type == UnitType.PROJ_ROW:
        # 3b. every v row (with its bias) to unit norm
        vw = [(p, a, b) for p, a, b in spans if ".v_proj.weight" in p.name]
        if vw:
            p, a, b = vw[0]
            D = ckpt.shape(p.name)[1]
            blk = c[:, a:b].reshape(n, p.width, D)
            ss = np.square(blk).sum(axis=2, dtype=np.float32)
            vb = [(q, qa, qb) for q, qa, qb in spans if q.name == p.name[: -len(".weight")] + ".bias"]
            if vb:
                _, ba, bb = vb[0]
                bias = c[:, ba:bb].reshape(n, p.width)
                ss = ss + np.square(bias)
            nr = np.sqrt(ss)
            inv = (1.0 / np.where(nr > 0, nr, 1.0)).astype(np.float32)
            blk *= inv[:, :, None]
            c[:, a:b] = blk.reshape(n, -1)
            if vb:
                bias *= inv
                c[:, ba:bb] = bias.reshape(n, -1)
    return c
