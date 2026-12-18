"""gpt-oss fused experts (GOSS1): per-expert slots from BF16 fused and MXFP4 checkpoints."""
import json
import struct

import numpy as np

from aibom_n import ops
from aibom_n.arch import plan
from aibom_n.formats import open_model
from aibom_n.slots import UnitType

FP4 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], np.float32)
L, E, H, I, NH, NKV, HD, V = 2, 4, 64, 32, 4, 2, 16, 50


def write_st(path, tensors):
    header, off, blobs = {}, 0, []
    for n, (dt, shape, b) in tensors.items():
        header[n] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def f32(a):
    return ("F32", a.shape, np.ascontiguousarray(a, np.float32).tobytes())


def build(tmp, rng):
    """Same model twice: MXFP4 experts, and the fused float32 tensors they dequantize to."""
    common, mx, dense = {}, {}, {}
    common["model.embed_tokens.weight"] = f32(rng.standard_normal((V, H)))
    common["lm_head.weight"] = f32(rng.standard_normal((V, H)))
    common["model.norm.weight"] = f32(np.ones(H))
    for l in range(L):
        p = f"model.layers.{l}."
        for n, s in (("q", NH * HD), ("k", NKV * HD), ("v", NKV * HD)):
            common[p + f"self_attn.{n}_proj.weight"] = f32(rng.standard_normal((s, H)))
            common[p + f"self_attn.{n}_proj.bias"] = f32(rng.standard_normal(s))
        common[p + "self_attn.o_proj.weight"] = f32(rng.standard_normal((H, NH * HD)))
        common[p + "self_attn.o_proj.bias"] = f32(rng.standard_normal(H))
        common[p + "self_attn.sinks"] = f32(rng.standard_normal(NH))
        common[p + "input_layernorm.weight"] = f32(np.ones(H))
        common[p + "post_attention_layernorm.weight"] = f32(np.ones(H))
        common[p + "mlp.router.weight"] = f32(rng.standard_normal((E, H)))
        common[p + "mlp.router.bias"] = f32(rng.standard_normal(E))
        common[p + "mlp.experts.gate_up_proj_bias"] = f32(rng.standard_normal((E, 2 * I)))
        common[p + "mlp.experts.down_proj_bias"] = f32(rng.standard_normal((E, H)))
        for t, (out, inn) in (("gate_up_proj", (2 * I, H)), ("down_proj", (H, I))):
            codes = rng.integers(0, 16, size=(E, out, inn // 32, 32)).astype(np.uint8)
            blocks = (codes[..., 0::2] | (codes[..., 1::2] << 4)).astype(np.uint8)
            scales = rng.integers(124, 130, size=(E, out, inn // 32)).astype(np.uint8)
            mx[p + f"mlp.experts.{t}_blocks"] = ("U8", blocks.shape, blocks.tobytes())
            mx[p + f"mlp.experts.{t}_scales"] = ("U8", scales.shape, scales.tobytes())
            vals = FP4[codes] * np.exp2(scales.astype(np.float32) - 127)[..., None]
            dense[p + f"mlp.experts.{t}"] = f32(vals.reshape(E, out, inn).transpose(0, 2, 1))     # [E, in, out]
    cfg = {"model_type": "gpt_oss", "architectures": ["GptOssForCausalLM"], "hidden_size": H, "num_hidden_layers": L,
           "num_attention_heads": NH, "num_key_value_heads": NKV, "head_dim": HD, "num_local_experts": E,
           "intermediate_size": I, "tie_word_embeddings": False}
    out = {}
    for name, extra, qc in (("mx", mx, {"quant_method": "mxfp4"}), ("bf", dense, None)):
        d = tmp / name
        d.mkdir()
        write_st(d / "model.safetensors", {**common, **extra})
        (d / "config.json").write_text(json.dumps({**cfg, **({"quantization_config": qc} if qc else {})}), encoding="utf-8")
        out[name] = d
    return out


def test_gptoss_slots_coverage_and_formats_agree(tmp_path):
    d = build(tmp_path, np.random.default_rng(0))
    mx, bf = open_model(d["mx"]), open_model(d["bf"])
    assert set(mx.names()) == set(bf.names())
    pm, pb = plan(mx), plan(bf)
    assert pm.architecture == "moe"
    c = pm.counts()
    assert c["ffn"] == L * E * I and c["router"] == L * E and c["head"] == L * NH and c["kv"] == L * NKV
    assert pm.counts() == pb.counts()
    total = sum(int(np.prod(mx.shape(n))) for n in mx.names())
    covered = sum(g.matrix(mx).size for g in pm.groups)
    assert covered == total                                      # every parameter in exactly one slot
    for gm, gb in zip(pm.groups, pb.groups):
        np.testing.assert_array_equal(gm.matrix(mx), gb.matrix(bf))
    # interleaving: neuron j of expert e reads gate column 2j and up column 2j+1 of the fused tensor
    fused = np.asarray(bf.ck.f32("model.layers.1.mlp.experts.gate_up_proj"))
    np.testing.assert_array_equal(bf.f32("model.layers.1.mlp.experts.2.gate_proj.weight")[5], fused[2][:, 10])
    np.testing.assert_array_equal(bf.f32("model.layers.1.mlp.experts.2.up_proj.weight")[5], fused[2][:, 11])


def test_gptoss_nibble_change_names_one_neuron(tmp_path):
    d = build(tmp_path, np.random.default_rng(1))
    pkg = tmp_path / "pkg"
    ops.mint(d["mx"], out=pkg)
    v = ops.verify(d["mx"], pkg)
    assert v["verdict"] == "exact"
    raw = bytearray((d["mx"] / "model.safetensors").read_bytes())
    hl = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8:8 + hl])
    t = hdr["model.layers.1.mlp.experts.gate_up_proj_blocks"]
    e, r, g, b = 3, 7, 0, 2                                      # expert 3, block row 7 -> neuron 3 (up half)
    shape = t["shape"]
    off = 8 + hl + t["data_offsets"][0] + ((e * shape[1] + r) * shape[2] + g) * shape[3] + b
    raw[off] ^= 0x01
    (d["mx"] / "model.safetensors").write_bytes(bytes(raw))
    v = ops.verify(d["mx"], pkg)
    assert v["non_exact"] == ["ffn/L1/B3/U3"]
