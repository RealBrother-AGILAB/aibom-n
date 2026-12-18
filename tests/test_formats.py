"""Format readers: GGUF (permuted q/k, quantized, stacked MoE experts), GPTQ and AWQ packing."""
import json

import numpy as np
import pytest

from aibom_n import ops
from aibom_n.formats import _AWQ_REVERSE, GGUFCheckpoint, PackedCheckpoint, open_model
from aibom_n.tensors import Checkpoint, DictCheckpoint, save_safetensors

from conftest import tiny_llama

gguf = pytest.importorskip("gguf")

_HF2GGUF = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight",
            "lm_head.weight": "output.weight"}
_LAYER = {"input_layernorm.weight": "attn_norm.weight", "post_attention_layernorm.weight": "ffn_norm.weight",
          "self_attn.q_proj.weight": "attn_q.weight", "self_attn.k_proj.weight": "attn_k.weight",
          "self_attn.v_proj.weight": "attn_v.weight", "self_attn.o_proj.weight": "attn_output.weight",
          "mlp.gate_proj.weight": "ffn_gate.weight", "mlp.up_proj.weight": "ffn_up.weight",
          "mlp.down_proj.weight": "ffn_down.weight", "mlp.gate.weight": "ffn_gate_inp.weight"}


def _permute(w, n_head):
    """llama.cpp convert_hf_to_gguf permute (HF half-split -> interleaved)."""
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def _write_gguf(ck, path, quant=None, moe=0):
    cfg = ck.config
    w = gguf.GGUFWriter(str(path), "llama")
    w.add_block_count(cfg["num_hidden_layers"])
    w.add_head_count(cfg["num_attention_heads"])
    w.add_head_count_kv(cfg["num_key_value_heads"])
    w.add_embedding_length(cfg["hidden_size"])
    experts = {}
    for n in ck.names():
        a = ck.f32(n)
        if n.endswith("q_proj.weight"):
            a = _permute(a, cfg["num_attention_heads"])
        if n.endswith("k_proj.weight"):
            a = _permute(a, cfg["num_key_value_heads"])
        if n in _HF2GGUF:
            g = _HF2GGUF[n]
        else:
            parts = n.split(".")
            L, rest = parts[2], ".".join(parts[3:])
            if ".experts." in n:
                e, kind = int(parts[5]), parts[6]
                experts.setdefault((L, kind), {})[e] = a
                continue
            if rest not in _LAYER:
                continue                                    # biases: not in this tiny llama export
            g = f"blk.{L}.{_LAYER[rest]}"
        if quant and a.ndim == 2:
            w.add_tensor(g, gguf.quants.quantize(a, quant), raw_dtype=quant)
        else:
            w.add_tensor(g, a)
    for (L, kind), d in experts.items():
        stack = np.stack([d[e] for e in sorted(d)])
        w.add_tensor(f"blk.{L}.ffn_{kind.split('_')[0]}_exps.weight", stack)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def test_gguf_unpermutes_and_matches_master(tmp_path, key):
    k, pub = key
    ck = DictCheckpoint.load(tiny_llama(bias=False), np.float32)
    ck.save(tmp_path / "m")
    _write_gguf(ck, tmp_path / "m.gguf")
    g = open_model(tmp_path / "m.gguf")
    assert isinstance(g, GGUFCheckpoint) and set(g.names()) == set(ck.names())
    for n in ck.names():
        assert np.array_equal(g.f32(n), ck.f32(n)), n
    ops.mint(tmp_path / "m", tmp_path / "p", key_path=k)
    assert ops.verify(tmp_path / "m.gguf", tmp_path / "p", pub)["verdict"] == "exact"


def test_gguf_quantized_and_moe(tmp_path, key):
    k, pub = key
    ck = DictCheckpoint.load(tiny_llama(bias=False, moe_experts=3), np.float32)
    ck.save(tmp_path / "m")
    _write_gguf(ck, tmp_path / "q.gguf", quant=gguf.GGMLQuantizationType.Q8_0)
    g = open_model(tmp_path / "q.gguf")
    assert g.shape("model.layers.1.mlp.experts.2.down_proj.weight") == ck.shape("model.layers.1.mlp.experts.2.down_proj.weight")
    ops.mint(tmp_path / "m", tmp_path / "p", key_path=k)
    v = ops.verify(tmp_path / "q.gguf", tmp_path / "p", pub)
    assert v["verdict"] == "requantized" and v["mismatched_slots"] == 0


# ---- GPTQ / AWQ ------------------------------------------------------------

def _pack_rows(v, bits=4):
    per = 32 // bits
    v = v.astype(np.uint32).reshape(v.shape[0] // per, per, v.shape[1])
    return sum(v[:, i, :] << np.uint32(bits * i) for i in range(per)).astype(np.uint32).view(np.int32)


def _pack_cols(v, bits=4, order=None):
    per = 32 // bits
    v = v.astype(np.uint32).reshape(v.shape[0], v.shape[1] // per, per)
    if order is not None:
        v = v[:, :, order]                    # nibble i holds column order[i]
    return sum(v[:, :, i] << np.uint32(bits * i) for i in range(per)).astype(np.uint32).view(np.int32)


def _quant(wt, group, rng):
    """wt [in, out] -> ints, zeros, scales with asymmetric 4-bit groups along `in`."""
    n_in, n_out = wt.shape
    gi = np.arange(n_in) // group
    lo = np.stack([wt[gi == g].min(0) for g in range(gi.max() + 1)])
    hi = np.stack([wt[gi == g].max(0) for g in range(gi.max() + 1)])
    sc = ((hi - lo) / 15).astype(np.float16).astype(np.float32)
    sc[sc == 0] = 1
    z = np.clip(np.rint(-lo / sc), 0, 15).astype(np.int64)
    q = np.clip(np.rint(wt / sc[gi]) + z[gi], 0, 15).astype(np.int64)
    return q, z, sc, gi


@pytest.mark.parametrize("method", ["gptq", "awq"])
def test_packed_int4_dequant_and_verify(tmp_path, key, method):
    k, pub = key
    rng = np.random.default_rng(3)
    ck = DictCheckpoint.load(tiny_llama(bias=False), np.float32)
    ck.save(tmp_path / "m")
    ops.mint(tmp_path / "m", tmp_path / "p", key_path=k)
    out, expect, group = {}, {}, 32
    for n in ck.names():
        a = ck.f32(n)
        if a.ndim != 2 or "embed" in n or "lm_head" in n:
            out[n] = a.astype(np.float16)
            continue
        p = n[: -len(".weight")]
        q, z, sc, gi = _quant(a.T, group, rng)           # [in, out]
        expect[n] = ((q - z[gi]) * sc[gi]).T.astype(np.float32)
        if method == "gptq":
            out[f"{p}.qweight"] = _pack_rows(q)
            out[f"{p}.qzeros"] = _pack_cols(z - 1)       # AutoGPTQ v1 stores zero - 1
            out[f"{p}.g_idx"] = gi.astype(np.int32)
        else:
            order = [0, 2, 4, 6, 1, 3, 5, 7]
            out[f"{p}.qweight"] = _pack_cols(q, order=order)
            out[f"{p}.qzeros"] = _pack_cols(z, order=order)
        out[f"{p}.scales"] = sc.astype(np.float16)
    d = tmp_path / method
    d.mkdir()
    save_safetensors(out, d / "model.safetensors")
    cfg = dict(ck.config, quantization_config={"quant_method": method, "bits": 4, "group_size": group,
                                                "version": "gemm"})
    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    m = open_model(d)
    assert isinstance(m, PackedCheckpoint) and m.method == method
    for n, e in expect.items():
        assert m.shape(n) == ck.shape(n)
        np.testing.assert_allclose(m.f32(n), e, rtol=0, atol=1e-6)
    v = ops.verify(d, tmp_path / "p", pub)
    assert v["verdict"] == "requantized" and v["mismatched_slots"] == 0


def test_mint_release_derived_from_master(tmp_path, key):
    k, pub = key
    ck = DictCheckpoint.load(tiny_llama(bias=False), np.float32)
    ck.save(tmp_path / "m")
    _write_gguf(ck, tmp_path / "q.gguf", quant=gguf.GGMLQuantizationType.Q8_0)
    ops.mint(tmp_path / "m", tmp_path / "master", key_path=k)
    r = ops.mint(tmp_path / "q.gguf", tmp_path / "release", key_path=k, derived_from=tmp_path / "master",
                 derived_from_pubkey=pub)
    assert r["derived_from"]["verdict_against_master"] == "requantized"
    assert ops.verify(tmp_path / "q.gguf", tmp_path / "release", pub)["verdict"] == "exact"
    from aibom_n.report import lineage
    assert lineage(tmp_path / "release")["by_origin"][0]["ref"] == 1


def test_release_mint_reads_the_model_once(tmp_path, key, monkeypatch):
    """mint --derived-from reuses its own fingerprints for the check against the master (one pass, same verdict)."""
    k, pub = key
    ck = DictCheckpoint.load(tiny_llama(bias=False), np.float32)
    ck.save(tmp_path / "m")
    _write_gguf(ck, tmp_path / "q.gguf", quant=gguf.GGMLQuantizationType.Q8_0)
    ops.mint(tmp_path / "m", tmp_path / "master", key_path=k)
    calls = []
    real = ops.fingerprint_model
    monkeypatch.setattr(ops, "fingerprint_model", lambda *a, **kw: calls.append(1) or real(*a, **kw))
    r = ops.mint(tmp_path / "q.gguf", tmp_path / "release", key_path=k, derived_from=tmp_path / "master",
                 derived_from_pubkey=pub)
    assert len(calls) == 1
    monkeypatch.setattr(ops, "fingerprint_model", real)
    v = ops.verify(tmp_path / "q.gguf", tmp_path / "master", pub)          # separate verify gives the same answer
    assert r["derived_from"]["verdict_against_master"] == v["verdict"] == "requantized"
    assert r["derived_from"]["mismatched_slots"] == v["mismatched_slots"]
