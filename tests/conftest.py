"""Tiny synthetic checkpoints so the suite runs offline in seconds."""
import ml_dtypes
import numpy as np
import pytest

from aibom_n.tensors import DictCheckpoint


def _w(rng, *shape):
    return (0.05 * rng.standard_normal(shape)).astype(ml_dtypes.bfloat16)


def tiny_llama(seed=0, layers=3, H=64, nh=4, nkv=2, I=96, vocab=128, bias=True, moe_experts=0):
    rng = np.random.default_rng(seed)
    hd = H // nh
    t = {"model.embed_tokens.weight": _w(rng, vocab, H), "model.norm.weight": np.ones(H, ml_dtypes.bfloat16),
         "lm_head.weight": _w(rng, vocab, H)}
    for L in range(layers):
        p = f"model.layers.{L}"
        t[f"{p}.input_layernorm.weight"] = np.ones(H, ml_dtypes.bfloat16)
        t[f"{p}.post_attention_layernorm.weight"] = np.ones(H, ml_dtypes.bfloat16)
        t[f"{p}.self_attn.q_proj.weight"] = _w(rng, nh * hd, H)
        t[f"{p}.self_attn.k_proj.weight"] = _w(rng, nkv * hd, H)
        t[f"{p}.self_attn.v_proj.weight"] = _w(rng, nkv * hd, H)
        t[f"{p}.self_attn.o_proj.weight"] = _w(rng, H, nh * hd)
        if bias:
            t[f"{p}.self_attn.q_proj.bias"] = _w(rng, nh * hd)
            t[f"{p}.self_attn.k_proj.bias"] = _w(rng, nkv * hd)
            t[f"{p}.self_attn.v_proj.bias"] = _w(rng, nkv * hd)
        if moe_experts:
            t[f"{p}.mlp.gate.weight"] = _w(rng, moe_experts, H)
            for e in range(moe_experts):
                q = f"{p}.mlp.experts.{e}"
                t[f"{q}.gate_proj.weight"] = _w(rng, I, H)
                t[f"{q}.up_proj.weight"] = _w(rng, I, H)
                t[f"{q}.down_proj.weight"] = _w(rng, H, I)
        else:
            t[f"{p}.mlp.gate_proj.weight"] = _w(rng, I, H)
            t[f"{p}.mlp.up_proj.weight"] = _w(rng, I, H)
            t[f"{p}.mlp.down_proj.weight"] = _w(rng, H, I)
    cfg = {"architectures": ["Qwen2ForCausalLM" if not moe_experts else "OlmoeForCausalLM"],
           "hidden_size": H, "num_attention_heads": nh, "num_key_value_heads": nkv,
           "intermediate_size": I, "num_hidden_layers": layers}
    return DictCheckpoint(t, cfg)


def tiny_neox(seed=0, layers=2, H=32, nh=4, I=128, vocab=64):
    rng = np.random.default_rng(seed)
    hd = H // nh
    t = {"gpt_neox.embed_in.weight": _w(rng, vocab, H), "embed_out.weight": _w(rng, vocab, H),
         "gpt_neox.final_layer_norm.weight": np.ones(H, ml_dtypes.bfloat16),
         "gpt_neox.final_layer_norm.bias": np.zeros(H, ml_dtypes.bfloat16)}
    for L in range(layers):
        p = f"gpt_neox.layers.{L}"
        t[f"{p}.attention.query_key_value.weight"] = _w(rng, 3 * H, H)
        t[f"{p}.attention.query_key_value.bias"] = _w(rng, 3 * H)
        t[f"{p}.attention.dense.weight"] = _w(rng, H, H)
        t[f"{p}.attention.dense.bias"] = _w(rng, H)
        t[f"{p}.mlp.dense_h_to_4h.weight"] = _w(rng, I, H)
        t[f"{p}.mlp.dense_h_to_4h.bias"] = _w(rng, I)
        t[f"{p}.mlp.dense_4h_to_h.weight"] = _w(rng, H, I)
        t[f"{p}.mlp.dense_4h_to_h.bias"] = _w(rng, H)
        t[f"{p}.input_layernorm.weight"] = np.ones(H, ml_dtypes.bfloat16)
        t[f"{p}.input_layernorm.bias"] = np.zeros(H, ml_dtypes.bfloat16)
    cfg = {"architectures": ["GPTNeoXForCausalLM"], "hidden_size": H, "num_attention_heads": nh,
           "intermediate_size": I, "num_hidden_layers": layers}
    return DictCheckpoint(t, cfg)


@pytest.fixture
def llama_dir(tmp_path):
    d = tmp_path / "tiny-llama"
    tiny_llama().save(d)
    return d


@pytest.fixture
def key(tmp_path):
    from aibom_n.manifest import generate_key
    k = tmp_path / "pub.key"
    return k, generate_key(k)


def cyclonedx_schema_error(bom, ver):
    """Official schema check. cyclonedx-python-lib opens its schema files in the platform encoding: read them as UTF-8."""
    import functools
    import json

    import pytest
    v = pytest.importorskip("cyclonedx.validation.json")
    from cyclonedx.schema import SchemaVersion
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(v, "open", functools.partial(open, encoding="utf-8"), raising=False)
        return v.JsonStrictValidator(SchemaVersion.V1_6 if ver == "1.6" else SchemaVersion.V1_7).validate_str(json.dumps(bom))
