"""dev21 (ARCH1): merged tensors, Qwen3.5 layout, Qwen2-MoE shared expert, canonical norm schemes."""
import json

import ml_dtypes
import numpy as np
import pytest

from aibom_n import canonical, ops
from aibom_n.arch import plan
from aibom_n.formats import open_model
from aibom_n.slots import DENSE_BLOCK, UnitType
from aibom_n.tensors import DictCheckpoint

from conftest import tiny_llama


def _w(rng, *shape):
    return (rng.standard_normal(shape) * 0.05).astype(ml_dtypes.bfloat16)


def _fp(path):
    p, uid, fps, sk, nm = ops.fingerprint_model(open_model(path))
    return {int(u): (f, bytes(s.tobytes())) for u, f, s in zip(uid, fps, sk)}, p


def _granite(rng, merged, L=2, H=32, E=4, I=16, nh=4, nkv=2):
    hd = H // nh
    t = {"model.embed_tokens.weight": _w(rng, 64, H), "model.norm.weight": np.ones(H, ml_dtypes.bfloat16)}
    for l in range(L):
        p = f"model.layers.{l}"
        t[f"{p}.input_layernorm.weight"] = np.ones(H, ml_dtypes.bfloat16)
        t[f"{p}.post_attention_layernorm.weight"] = np.ones(H, ml_dtypes.bfloat16)
        for n, r in (("q_proj", nh * hd), ("k_proj", nkv * hd), ("v_proj", nkv * hd)):
            t[f"{p}.self_attn.{n}.weight"] = _w(rng, r, H)
        t[f"{p}.self_attn.o_proj.weight"] = _w(rng, H, nh * hd)
        inp, out, rt = _w(rng, E, 2 * I, H), _w(rng, E, H, I), _w(rng, E, H)
        b = f"{p}.block_sparse_moe"
        if merged:
            t[f"{b}.input_linear.weight"], t[f"{b}.output_linear.weight"], t[f"{b}.router.layer.weight"] = inp, out, rt
        else:
            for e in range(E):
                t[f"{b}.experts.{e}.w1.weight"] = inp[e, :I]
                t[f"{b}.experts.{e}.w3.weight"] = inp[e, I:]
                t[f"{b}.experts.{e}.w2.weight"] = out[e]
            t[f"{b}.gate.weight"] = rt
    cfg = {"architectures": ["GraniteMoeForCausalLM"], "model_type": "granitemoe", "hidden_size": H,
           "num_attention_heads": nh, "num_key_value_heads": nkv, "num_hidden_layers": L}
    return DictCheckpoint(t, cfg)


def _phi3(rng, merged, L=2, H=32, I=48, nh=4, nkv=2):
    hd = H // nh
    t = {"model.embed_tokens.weight": _w(rng, 64, H), "model.norm.weight": np.ones(H, ml_dtypes.bfloat16)}
    for l in range(L):
        p = f"model.layers.{l}"
        t[f"{p}.input_layernorm.weight"] = np.ones(H, ml_dtypes.bfloat16)
        t[f"{p}.post_attention_layernorm.weight"] = np.ones(H, ml_dtypes.bfloat16)
        qkv, gu = _w(rng, (nh + 2 * nkv) * hd, H), _w(rng, 2 * I, H)
        if merged:
            t[f"{p}.self_attn.qkv_proj.weight"] = qkv
            t[f"{p}.mlp.gate_up_proj.weight"] = gu
        else:
            q, k = nh * hd, nkv * hd
            t[f"{p}.self_attn.q_proj.weight"], t[f"{p}.self_attn.k_proj.weight"] = qkv[:q], qkv[q:q + k]
            t[f"{p}.self_attn.v_proj.weight"] = qkv[q + k:]
            t[f"{p}.mlp.gate_proj.weight"], t[f"{p}.mlp.up_proj.weight"] = gu[:I], gu[I:]
        t[f"{p}.self_attn.o_proj.weight"] = _w(rng, H, nh * hd)
        t[f"{p}.mlp.down_proj.weight"] = _w(rng, H, I)
    cfg = {"architectures": ["Phi3ForCausalLM"], "model_type": "phi3", "hidden_size": H,
           "num_attention_heads": nh, "num_key_value_heads": nkv, "num_hidden_layers": L}
    return DictCheckpoint(t, cfg)


@pytest.mark.parametrize("make", [_granite, _phi3])
def test_merged_and_split_give_the_same_slots(tmp_path, make):
    make(np.random.default_rng(1), merged=True).save(tmp_path / "m")
    make(np.random.default_rng(1), merged=False).save(tmp_path / "s")
    a, pa = _fp(tmp_path / "m")
    b, pb = _fp(tmp_path / "s")
    assert a == b                                     # same uids, exact fingerprints and sketches
    assert pa.counts().get("ffn", 0) > 0 and pa.counts() == pb.counts()


def test_granite_moe_slot_counts(tmp_path):
    _granite(np.random.default_rng(0), merged=True).save(tmp_path / "m")
    c = plan(open_model(tmp_path / "m")).counts()
    assert c["ffn"] == 2 * 4 * 16 and c["router"] == 2 * 4 and c["head"] == 2 * 4 and c["kv"] == 2 * 2


def test_merged_view_keeps_origin_and_params(tmp_path, key):
    _granite(np.random.default_rng(2), merged=True).save(tmp_path / "m")
    ck = open_model(tmp_path / "m")
    from aibom_n.tensors import Checkpoint
    raw = Checkpoint(tmp_path / "m")
    assert ck.origin_hash() == raw.origin_hash()
    assert sum(int(np.prod(ck.shape(n))) for n in ck.names()) == sum(int(np.prod(raw.shape(n))) for n in raw.names())
    ops.mint(tmp_path / "m", tmp_path / "p", key_path=key[0])
    assert ops.verify(tmp_path / "m", tmp_path / "p", key[1])["verdict"] == "exact"


def _qwen35(rng, L=4, H=32, I=40, nh=2, nkv=1, hd=16):
    t = {"model.language_model.embed_tokens.weight": _w(rng, 64, H),
         "model.language_model.norm.weight": np.zeros(H, ml_dtypes.bfloat16),
         "model.visual.blocks.0.attn.qkv.weight": _w(rng, 24, 8), "mtp.fc.weight": _w(rng, H, 2 * H)}
    for l in range(L):
        p = f"model.language_model.layers.{l}"
        t[f"{p}.input_layernorm.weight"] = np.zeros(H, ml_dtypes.bfloat16)
        t[f"{p}.post_attention_layernorm.weight"] = np.zeros(H, ml_dtypes.bfloat16)
        if l % 2:   # full attention with a per-head output gate
            t[f"{p}.self_attn.q_proj.weight"] = _w(rng, 2 * nh * hd, H)
            t[f"{p}.self_attn.k_proj.weight"] = _w(rng, nkv * hd, H)
            t[f"{p}.self_attn.v_proj.weight"] = _w(rng, nkv * hd, H)
            t[f"{p}.self_attn.o_proj.weight"] = _w(rng, H, nh * hd)
            t[f"{p}.self_attn.q_norm.weight"] = np.zeros(hd, ml_dtypes.bfloat16)
        else:       # linear attention: tensors only
            t[f"{p}.linear_attn.in_proj_qkv.weight"] = _w(rng, 3 * H, H)
            t[f"{p}.linear_attn.out_proj.weight"] = _w(rng, H, H)
        t[f"{p}.mlp.gate_proj.weight"] = _w(rng, I, H)
        t[f"{p}.mlp.up_proj.weight"] = _w(rng, I, H)
        t[f"{p}.mlp.down_proj.weight"] = _w(rng, H, I)
    for n in ("gate_proj", "up_proj"):
        t[f"mtp.layers.0.mlp.{n}.weight"] = _w(rng, I, H)
    t["mtp.layers.0.mlp.down_proj.weight"] = _w(rng, H, I)
    cfg = {"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5",
           "text_config": {"model_type": "qwen3_5_text", "hidden_size": H, "num_attention_heads": nh,
                           "num_key_value_heads": nkv, "head_dim": hd, "num_hidden_layers": L},
           "vision_config": {"hidden_size": 8}}
    return DictCheckpoint(t, cfg)


def test_qwen35_layout(tmp_path, key):
    ck = _qwen35(np.random.default_rng(3))
    p = plan(ck)
    c = p.counts()
    assert c["ffn"] == 4 * 40 and c["head"] == 2 * 2 and c["kv"] == 2 * 1   # mtp FFN stays TENSOR slots
    heads = [g for g in p.groups if g.unit_type == UnitType.ATTN_HEAD][0]
    assert heads.parts[0].width == 32                                     # query + gate rows per head
    assert canonical.norm_scheme(ck)["offset"] == 1.0
    ck.save(tmp_path / "m")
    ops.mint(tmp_path / "m", tmp_path / "p", key_path=key[0])
    m = json.loads((tmp_path / "p" / "manifest.json").read_text(encoding="utf-8"))
    assert m["sketch"]["canonical"] == {"version": 1, "norm": "1+gamma"}
    assert ops.verify(tmp_path / "m", tmp_path / "p", key[1])["verdict"] == "exact"


def test_qwen2_moe_shared_expert(tmp_path):
    base = tiny_llama(bias=False, moe_experts=3, I=24, layers=2)
    t = dict(base.tensors)
    rng = np.random.default_rng(4)
    for l in range(2):
        sp = f"model.layers.{l}.mlp.shared_expert"
        t[f"{sp}.gate_proj.weight"], t[f"{sp}.up_proj.weight"] = _w(rng, 56, 64), _w(rng, 56, 64)
        t[f"{sp}.down_proj.weight"] = _w(rng, 64, 56)
        t[f"model.layers.{l}.mlp.shared_expert_gate.weight"] = _w(rng, 1, 64)
    p = plan(DictCheckpoint(t, dict(base.config)))
    shared = [s for g in p.groups if g.unit_type == UnitType.FFN_NEURON for s in g.slot_ids if s.block_id == DENSE_BLOCK]
    assert len(shared) == 2 * 56 and p.counts()["ffn"] == 2 * (3 * 24 + 56) and p.counts()["router"] == 2 * 3


def _scaled_norms(ck, seed):
    rng = np.random.default_rng(seed)
    for n in ck.names():
        if n.endswith("layernorm.weight"):
            ck.tensors[n] = rng.uniform(-0.5, 0.5, ck.tensors[n].shape).astype(np.float32)
    return ck


def _gemma2(seed=0):
    ck = DictCheckpoint.load(tiny_llama(seed=seed, bias=False), np.float32)
    t = ck.tensors
    for l in range(3):
        p = f"model.layers.{l}"
        t[f"{p}.pre_feedforward_layernorm.weight"] = np.zeros(64, np.float32)
        t[f"{p}.post_feedforward_layernorm.weight"] = np.zeros(64, np.float32)
    ck.config["model_type"] = "gemma2"
    return _scaled_norms(ck, seed + 7)


def _fold_gemma(ck, seed=5):
    """AWQ-style folding on a zero-centred model: (1 + g) / s, W diag(s); up -> down."""
    f = DictCheckpoint(dict((k, v.copy()) for k, v in ck.tensors.items()), dict(ck.config))
    rng = np.random.default_rng(seed)
    t = f.tensors
    for l in range(3):
        p = f"model.layers.{l}"
        H = t[f"{p}.input_layernorm.weight"].shape[0]
        for norm, lin in (("input_layernorm", ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")),
                          ("pre_feedforward_layernorm", ("mlp.gate_proj", "mlp.up_proj"))):
            s = np.exp(rng.uniform(-np.log(2), np.log(2), H)).astype(np.float32)
            t[f"{p}.{norm}.weight"] = (1 + t[f"{p}.{norm}.weight"]) / s - 1
            for x in lin:
                t[f"{p}.{x}.weight"] = t[f"{p}.{x}.weight"] * s[None, :]
        I = t[f"{p}.mlp.up_proj.weight"].shape[0]
        su = np.exp(rng.uniform(-np.log(2), np.log(2), I)).astype(np.float32)
        t[f"{p}.mlp.up_proj.weight"] = t[f"{p}.mlp.up_proj.weight"] / su[:, None]
        t[f"{p}.mlp.down_proj.weight"] = t[f"{p}.mlp.down_proj.weight"] * su[None, :]
    return f


def test_gemma2_canonical_is_invariant_to_folding():
    ck = _gemma2()
    fo = _fold_gemma(ck)
    sch = canonical.norm_scheme(ck)
    assert sch["offset"] == 1.0 and sch["ffn_norm"] == "pre_feedforward_layernorm" and not sch["off"]
    for g, gf in zip(plan(ck).groups, plan(fo).groups):
        if g.unit_type == UnitType.TENSOR and "post_" in g.parts[0].name:
            continue
        a = canonical.canonical_matrix(g, g.matrix(ck), ck)
        b = canonical.canonical_matrix(gf, gf.matrix(fo), fo)
        assert np.allclose(a, b, rtol=1e-4, atol=1e-5), (g.unit_type, g.layer, g.parts[0].name)


def test_gemma2_wrong_scheme_would_not_be_invariant():
    """Control: with plain gamma and post_attention_layernorm the same folding is not undone."""
    ck = _gemma2()
    fo = _fold_gemma(ck)
    for c in (ck, fo):
        c._aibom_norm_scheme = {"offset": 0.0, "ffn_norm": "post_attention_layernorm", "off": None, "model_type": ""}
    g, gf = [(g, gf) for g, gf in zip(plan(ck).groups, plan(fo).groups) if g.unit_type == UnitType.FFN_NEURON][0]
    a = canonical.canonical_matrix(g, g.matrix(ck), ck)
    b = canonical.canonical_matrix(gf, gf.matrix(fo), fo)
    assert not np.allclose(a, b, rtol=1e-3, atol=1e-4)


def test_post_norm_turns_canonical_off(tmp_path, key):
    t = dict(tiny_llama(bias=False).tensors)
    for l in range(3):
        p = f"model.layers.{l}"
        t[f"{p}.post_feedforward_layernorm.weight"] = t.pop(f"{p}.input_layernorm.weight")
    ck = DictCheckpoint(t, {**tiny_llama(bias=False).config, "model_type": "olmo2"})
    ck.save(tmp_path / "m")
    ops.mint(tmp_path / "m", tmp_path / "p", key_path=key[0])
    m = json.loads((tmp_path / "p" / "manifest.json").read_text(encoding="utf-8"))
    assert "version" not in m["sketch"]["canonical"] and "post-norm" in m["sketch"]["canonical"]["off"]
    v = ops.verify(tmp_path / "m", tmp_path / "p", key[1])
    assert v["verdict"] == "exact" and "canonical" not in v


def test_llama_scheme_unchanged():
    sch = canonical.norm_scheme(tiny_llama())
    assert sch == {"offset": 0.0, "ffn_norm": "post_attention_layernorm", "off": None, "model_type": ""}
