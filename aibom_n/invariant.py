"""Rotation- and permutation-invariant model fingerprint (SEC2), shared with the neuron-map tools.

A function-preserving change of basis in the residual stream (x -> R x with R orthogonal, after folding each
RMSNorm/LayerNorm weight into the matrices that read its output) turns every reading matrix W into W R^T and every
writing matrix into R W; permuting FFN neurons or attention heads permutes rows / columns. None of these change the
singular values of a matrix. So the fingerprint of a model is, per matrix, its singular values after the norm weights
are folded in:

    reading matrices (q, k, v, gate, up, fused qkv, h_to_4h, lm_head):  W * gamma_of_the_norm_before_it
    writing matrices (o, down, dense, 4h_to_h) and the input embedding: as stored

Usage: `fp = invariant_fingerprint(open_model(path))`; `d = distance(fp_a, fp_b)`; same model if d <= THRESHOLD.
Version 1 does not cover per-neuron rescaling between up and down or per-head q/k (v/o) rescaling; version 2
(`invariant_fingerprint_v2`, THRESHOLD_V2, below) does.
"""
from __future__ import annotations

import re

import numpy as np

FORMAT = "aibom-n invariant fingerprint 1"

# (regex on the tensor name, role, norm tensor name pattern with {i} = layer, or None)
LLAMA = [
    (r"^model\.layers\.(\d+)\.self_attn\.(q|k|v)_proj\.weight$", "read", "model.layers.{i}.input_layernorm.weight"),
    (r"^model\.layers\.(\d+)\.self_attn\.o_proj\.weight$", "write", None),
    (r"^model\.layers\.(\d+)\.mlp\.(gate|up)_proj\.weight$", "read", "model.layers.{i}.post_attention_layernorm.weight"),
    (r"^model\.layers\.(\d+)\.mlp\.down_proj\.weight$", "write", None),
]
NEOX = [
    (r"^gpt_neox\.layers\.(\d+)\.attention\.query_key_value\.weight$", "read", "gpt_neox.layers.{i}.input_layernorm.weight"),
    (r"^gpt_neox\.layers\.(\d+)\.attention\.dense\.weight$", "write", None),
    (r"^gpt_neox\.layers\.(\d+)\.mlp\.dense_h_to_4h\.weight$", "read", "gpt_neox.layers.{i}.post_attention_layernorm.weight"),
    (r"^gpt_neox\.layers\.(\d+)\.mlp\.dense_4h_to_h\.weight$", "write", None),
]
EMBED = {"llama": ("model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"),
         "neox": ("gpt_neox.embed_in.weight", "embed_out.weight", "gpt_neox.final_layer_norm.weight")}


def _family(names: set[str]) -> str:
    if "gpt_neox.embed_in.weight" in names:
        return "neox"
    if "model.embed_tokens.weight" in names:
        return "llama"
    raise ValueError("invariant fingerprint: unknown architecture (Llama family or GPT-NeoX expected)")


def singular_values(w: np.ndarray, rows: int = 1 << 15) -> np.ndarray:
    """Singular values (descending) from the Gram matrix of the smaller side; float64 accumulation in row chunks."""
    w = np.asarray(w, dtype=np.float32)
    if w.shape[0] < w.shape[1]:
        w = w.T
    n = w.shape[1]
    g = np.zeros((n, n), np.float64)
    for a in range(0, w.shape[0], rows):
        c = w[a:a + rows]
        g += (c.T @ c).astype(np.float64)
    ev = np.linalg.eigvalsh(g)
    return np.sqrt(np.clip(ev, 0, None))[::-1]


def matrices(ckpt):
    """Yield (key, canonical matrix) in a fixed order: per layer the attention and MLP matrices, then embeddings."""
    names = set(ckpt.names())
    fam = _family(names)
    pats = LLAMA if fam == "llama" else NEOX
    cfg = getattr(ckpt, "config", {}) or {}
    rows = []
    for n in names:
        for pi, (rx, role, norm) in enumerate(pats):
            m = re.match(rx, n)
            if m:
                rows.append((int(m.group(1)), pi, n, role, norm.format(i=m.group(1)) if norm else None))
    rows.sort()
    for layer, _, n, role, norm in rows:
        w = ckpt.f32(n)
        if role == "read" and norm in names:
            w = w * ckpt.f32(norm)[None, :]
        yield n, w
    emb, head, fnorm = EMBED[fam]
    yield emb, ckpt.f32(emb)
    h = head if head in names else (emb if cfg.get("tie_word_embeddings", True) else None)
    if h is not None:
        w = ckpt.f32(h)
        if fnorm in names:
            w = w * ckpt.f32(fnorm)[None, :]
        yield "lm_head(folded)", w


def invariant_fingerprint(ckpt) -> dict:
    """{'format', 'family', 'matrices': {key: singular values (float64 list)}} with layer-indexed keys kept as stored."""
    out = {}
    for key, w in matrices(ckpt):
        out[key] = singular_values(w)
    return {"format": FORMAT, "family": _family(set(ckpt.names())), "matrices": out}


THRESHOLD_V2 = 0.0031  # SCL1 calibration (pre-registered): rescaled SmolLM2 copies <= 9.8e-5, Pythia 70m/14m >= 0.099
THRESHOLD = 0.0018   # SEC2 calibration (pre-registered): SmolLM2 copies <= 6.7e-5, Pythia 70m/14m seed pairs >= 0.048


def distance(a: dict, b: dict, detail: bool = False):
    """Median over shared matrices of ||s_a - s_b|| / ||s_a||. Matrices with different shapes or names are skipped
    and counted; no shared matrix means the models cannot be compared (returns inf)."""
    ma, mb = a["matrices"], b["matrices"]
    per = {}
    for k, sa in ma.items():
        sb = mb.get(k)
        if sb is None or len(sb) != len(sa):
            continue
        sa_, sb_ = np.asarray(sa, np.float64), np.asarray(sb, np.float64)
        den = np.linalg.norm(sa_)
        per[k] = float(np.linalg.norm(sa_ - sb_) / den) if den > 0 else float(np.linalg.norm(sb_) > 0)
    d = float(np.median(list(per.values()))) if per else float("inf")
    if not detail:
        return d
    return {"distance": d, "compared": len(per), "skipped": len(ma) - len(per), "per_matrix": per}


def to_json(fp: dict) -> dict:
    return {"format": fp["format"], "family": fp["family"],
            "matrices": {k: [float(x) for x in v] for k, v in fp["matrices"].items()}}


def from_json(d: dict) -> dict:
    return {"format": d["format"], "family": d["family"],
            "matrices": {k: np.asarray(v, np.float64) for k, v in d["matrices"].items()}}


# ---- version 2: also invariant to rescalings that keep the function (SCL1) ------------------------------------
#
# Besides x -> R x and permutations, a transformer keeps its function under
#   * SwiGLU neuron rescaling: up row j * c, down column j / c (c != 0, sign included)
#   * per KV group q/k rescaling or any A with A^T A^-T = I: W_q,h -> A W_q,h, W_k,g -> A^-T W_k,g (heads h in g)
#   * per KV group v/o change of basis: W_v,g -> B W_v,g, W_o,h -> W_o,h B^-1 (heads h in g), B invertible
# Version 2 fingerprints the products these leave alone, per layer:
#   QK = vertical stack over query heads of W_q,h^T W_k,g(h)   (H x H blocks)  -> singular values
#   OV = vertical stack over query heads of W_o,h W_v,g(h)     (H x H blocks)  -> singular values
#   UD = W_down (W_up * gamma)                                  (H x H)         -> singular values
#   G  = W_gate * gamma (the gate cannot be rescaled through its nonlinearity) -> singular values
# plus the embeddings as in version 1. All are unchanged by rotation (blocks become R M R^T) and permutation.

FORMAT_V2 = "aibom-n invariant fingerprint 2"


def _sv_gram(g: np.ndarray) -> np.ndarray:
    ev = np.linalg.eigvalsh((g + g.T) / 2)
    return np.sqrt(np.clip(ev, 0, None))[::-1]


def _heads_cfg(cfg, H):
    nh = cfg.get("num_attention_heads")
    nkv = cfg.get("num_key_value_heads") or nh
    hd = cfg.get("head_dim") or H // nh
    return nh, nkv, hd


def _qk_ov(wq, wk, wv, wo, nh, nkv, hd):
    """Gram matrices sum_h (Wq_h^T Wk_g)^T (Wq_h^T Wk_g) and sum_h (Wo_h Wv_g)^T (Wo_h Wv_g), each H x H (float64)."""
    H = wq.shape[1]
    per = nh // nkv
    gq = np.zeros((H, H))
    go = np.zeros((H, H))
    for g in range(nkv):
        k = wk[g * hd:(g + 1) * hd].astype(np.float64)
        v = wv[g * hd:(g + 1) * hd].astype(np.float64)
        mq = np.zeros((hd, hd))
        mo = np.zeros((hd, hd))
        for h in range(g * per, (g + 1) * per):
            q = wq[h * hd:(h + 1) * hd].astype(np.float64)
            o = wo[:, h * hd:(h + 1) * hd].astype(np.float64)
            mq += q @ q.T
            mo += o.T @ o
        gq += k.T @ mq @ k
        go += v.T @ mo @ v
    return gq, go


def _ud(down, up):
    """Singular values of W_down @ W_up (H x H): product in float32, Gram matrix and eigenvalues in float64."""
    p_ = down.astype(np.float32) @ up.astype(np.float32)          # H x H
    p_ = p_.astype(np.float64)
    return _sv_gram(p_.T @ p_)


def invariant_fingerprint_v2(ckpt) -> dict:
    names = set(ckpt.names())
    fam = _family(names)
    cfg = getattr(ckpt, "config", {}) or {}
    out = {}
    layers = sorted({int(m.group(1)) for n in names if (m := re.match(r"^(?:model|gpt_neox)\.layers\.(\d+)\.", n))})
    for L in layers:
        if fam == "llama":
            p = f"model.layers.{L}."
            g1 = ckpt.f32(p + "input_layernorm.weight") if p + "input_layernorm.weight" in names else None
            g2 = ckpt.f32(p + "post_attention_layernorm.weight") if p + "post_attention_layernorm.weight" in names else None
            fold = lambda w, g: w * g[None, :] if g is not None else w
            wq = fold(ckpt.f32(p + "self_attn.q_proj.weight"), g1)
            wk = fold(ckpt.f32(p + "self_attn.k_proj.weight"), g1)
            wv = fold(ckpt.f32(p + "self_attn.v_proj.weight"), g1)
            wo = ckpt.f32(p + "self_attn.o_proj.weight")
            nh, nkv, hd = _heads_cfg(cfg, wq.shape[1])
            gq, go = _qk_ov(wq, wk, wv, wo, nh, nkv, hd)
            out[f"L{L}.QK"] = _sv_gram(gq)
            out[f"L{L}.OV"] = _sv_gram(go)
            if p + "mlp.up_proj.weight" in names:
                out[f"L{L}.UD"] = _ud(ckpt.f32(p + "mlp.down_proj.weight"), fold(ckpt.f32(p + "mlp.up_proj.weight"), g2))
                out[f"L{L}.G"] = singular_values(fold(ckpt.f32(p + "mlp.gate_proj.weight"), g2))
        else:
            p = f"gpt_neox.layers.{L}."
            g1 = ckpt.f32(p + "input_layernorm.weight")
            g2 = ckpt.f32(p + "post_attention_layernorm.weight")
            qkv = ckpt.f32(p + "attention.query_key_value.weight") * g1[None, :]
            H = qkv.shape[1]
            nh = cfg.get("num_attention_heads")
            hd = H // nh
            r = qkv.reshape(nh, 3, hd, H)
            wq, wk, wv = (r[:, i].reshape(nh * hd, H) for i in range(3))
            gq, go = _qk_ov(wq, wk, wv, ckpt.f32(p + "attention.dense.weight"), nh, nh, hd)
            out[f"L{L}.QK"] = _sv_gram(gq)
            out[f"L{L}.OV"] = _sv_gram(go)
            out[f"L{L}.UD"] = _ud(ckpt.f32(p + "mlp.dense_4h_to_h.weight"), ckpt.f32(p + "mlp.dense_h_to_4h.weight") * g2[None, :])
    emb, head, fnorm = EMBED[fam]
    out["embed"] = singular_values(ckpt.f32(emb))
    h = head if head in names else (emb if cfg.get("tie_word_embeddings", True) else None)
    if h is not None:
        w = ckpt.f32(h)
        if fnorm in names:
            w = w * ckpt.f32(fnorm)[None, :]
        out["lm_head(folded)"] = singular_values(w)
    return {"format": FORMAT_V2, "family": fam, "matrices": out}
