"""dev18 (QREP1): reproducible-quantization check — block comparison, slot mapping, recipes."""
import json

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")

from aibom_n.requant import RecipeError, compare, load_recipe, to_slots, _meta  # noqa: E402

COMMIT = "77a37b367baaca967afca253eb0dec50987986c2"


def _write(path, tensors, n_head=4, n_kv=2, hidden=64):
    w = gguf.GGUFWriter(str(path), "llama")
    w.add_block_count(1)
    w.add_embedding_length(hidden)
    w.add_head_count(n_head)
    w.add_head_count_kv(n_kv)
    w.add_feed_forward_length(96)
    for name, (arr, qtype) in tensors.items():
        if qtype == "F32":
            w.add_tensor(name, arr.astype(np.float32))
        else:
            q = gguf.quants.quantize(arr.astype(np.float32), gguf.GGMLQuantizationType.Q8_0)
            w.add_tensor(name, q, raw_shape=q.shape, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _model(seed=0):
    r = np.random.default_rng(seed)
    hid, inter = 64, 96
    return {"blk.0.ffn_gate.weight": (r.standard_normal((inter, hid)), "Q8_0"),
            "blk.0.ffn_up.weight": (r.standard_normal((inter, hid)), "Q8_0"),
            "blk.0.ffn_down.weight": (r.standard_normal((hid, inter)), "Q8_0"),
            "blk.0.attn_q.weight": (r.standard_normal((hid, hid)), "Q8_0"),
            "blk.0.attn_k.weight": (r.standard_normal((32, hid)), "Q8_0"),
            "blk.0.attn_output.weight": (r.standard_normal((hid, hid)), "Q8_0"),
            "blk.0.attn_norm.weight": (r.standard_normal(hid), "F32")}


def test_identical_files_reproduce(tmp_path):
    m = _model()
    _write(tmp_path / "a.gguf", m)
    _write(tmp_path / "b.gguf", m)
    c = compare(tmp_path / "a.gguf", tmp_path / "b.gguf")
    assert c["bytes_differing"] == 0 and c["blocks_differing"] == 0 and not c["type_or_shape_differs"]
    assert len(c["tensors"]) == 7


def test_row_changes_map_to_exact_slots(tmp_path):
    m = _model()
    _write(tmp_path / "a.gguf", m)
    t = {k: (v[0].copy(), v[1]) for k, v in m.items()}
    t["blk.0.ffn_gate.weight"][0][5, 40] += 0.5          # neuron 5, block 1
    t["blk.0.ffn_up.weight"][0][77, 3] -= 0.5            # neuron 77
    t["blk.0.attn_q.weight"][0][35, 0] += 0.5            # head 35 // 16 = 2
    t["blk.0.attn_k.weight"][0][20, 9] += 0.5            # kv group 20 // 16 = 1
    t["blk.0.ffn_down.weight"][0][3, 33] += 0.5          # column 33 -> neurons 32..63
    t["blk.0.attn_norm.weight"][0][0] += 1.0
    _write(tmp_path / "b.gguf", t)
    c = compare(tmp_path / "a.gguf", tmp_path / "b.gguf")
    s = to_slots(c, _meta(tmp_path / "a.gguf"))
    assert s["exact"] == sorted(["ffn/L0/B-/U5", "ffn/L0/B-/U77", "head/L0/B-/U2", "kv/L0/B-/U1"])
    assert c["tensors"]["blk.0.ffn_gate.weight"]["diff"] == {5: [1]}
    assert s["column_ranges"] == [{"tensor": "blk.0.ffn_down.weight", "row": 3, "neurons": [32, 63]}]
    assert s["whole_tensors"] == ["blk.0.attn_norm.weight"]


def test_type_change_is_reported(tmp_path):
    m = _model()
    _write(tmp_path / "a.gguf", m)
    t = dict(m)
    t["blk.0.attn_norm.weight"] = (m["blk.0.attn_norm.weight"][0], "F32")
    t["blk.0.ffn_down.weight"] = (m["blk.0.ffn_down.weight"][0], "F32")
    _write(tmp_path / "b.gguf", t)
    c = compare(tmp_path / "a.gguf", tmp_path / "b.gguf")
    assert [d["name"] for d in c["type_or_shape_differs"]] == ["blk.0.ffn_down.weight"]


def test_recipe_validation(tmp_path):
    r = load_recipe({"tool": "llama.cpp", "commit": COMMIT, "outtype": "bf16", "qtype": "Q4_K_M", "threads": 2})
    assert r["type"] == "aibom-n/quant-recipe/v1" and r["imatrix_sha256"] is None
    with pytest.raises(RecipeError):
        load_recipe({"tool": "llama.cpp", "commit": COMMIT, "outtype": "bf16"})
    with pytest.raises(RecipeError):
        load_recipe({"tool": "llama.cpp", "commit": COMMIT, "outtype": "bf16", "qtype": "Q4_K_M", "surprise": 1})
    with pytest.raises(RecipeError):
        load_recipe({"tool": "other", "commit": COMMIT, "outtype": "bf16", "qtype": "Q4_K_M"})


def test_recipe_is_signed_into_manifest(key, tmp_path):
    from aibom_n import ops
    from aibom_n.manifest import read_manifest, verify_package
    from test_canonical import _master
    k, pub = key
    d = tmp_path / "m"
    _master().save(d)
    rec = {"tool": "llama.cpp", "commit": COMMIT, "outtype": "bf16", "qtype": "Q4_K_M", "threads": 2}
    (tmp_path / "r.json").write_text(json.dumps(rec), encoding="utf-8")
    ops.mint(d, tmp_path / "p", key_path=k, quant_recipe=tmp_path / "r.json")
    assert read_manifest(tmp_path / "p")["quant_recipe"]["qtype"] == "Q4_K_M"
    assert verify_package(tmp_path / "p", pub)["ok"]


def test_gguf_reader_trims_padded_dims(tmp_path):
    """Newer GGUF writers pad tensors to 4 dims; the reader and the comparison use the logical shape."""
    from aibom_n.formats import open_model
    m = _model()
    _write(tmp_path / "a.gguf", m)
    ck = open_model(tmp_path / "a.gguf")
    assert ck.shape("model.layers.0.self_attn.q_proj.weight") == (64, 64)
    assert ck.shape("model.layers.0.input_layernorm.weight") == (64,)
    a = ck.f32("model.layers.0.self_attn.q_proj.weight")          # llama arch: un-permuted on read
    assert a.shape == (64, 64)
    assert ck.f32("model.layers.0.mlp.gate_proj.weight").shape == (96, 64)
