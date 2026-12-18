"""Permutation alignment (dev19, PERM1): re-ordered neurons, heads and experts are matched back."""
import ml_dtypes
import numpy as np
import pytest

from aibom_n import ops
from aibom_n.tensors import DictCheckpoint

from conftest import tiny_llama


def _shuffle(ck, seed=7, cross_group=False, experts=False):
    """Function-preserving re-order of every layer. Returns (new checkpoint, truth).
    truth[name][new_index] = original index."""
    rng = np.random.default_rng(seed)
    t = {k: np.array(v) for k, v in ck.tensors.items()}
    cfg = ck.config
    nh, nkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    hd = cfg["hidden_size"] // nh
    G = nh // nkv
    truth = {}
    for L in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{L}"
        kv = rng.permutation(nkv)
        if cross_group:
            heads = rng.permutation(nh)                       # NOT function-preserving: heads leave their group
        else:
            heads = np.concatenate([kv[g] * G + rng.permutation(G) for g in range(nkv)])
        rows = lambda order, w: np.concatenate([np.arange(o * w, (o + 1) * w) for o in order])
        for n, order, w in (("q_proj", heads, hd), ("k_proj", kv, hd), ("v_proj", kv, hd)):
            for suf in ("weight", "bias"):
                k = f"{p}.self_attn.{n}.{suf}"
                if k in t:
                    t[k] = t[k][rows(order, w)]
        t[f"{p}.self_attn.o_proj.weight"] = t[f"{p}.self_attn.o_proj.weight"][:, rows(heads, hd)]
        truth[f"head/L{L}/B-"] = heads.tolist()
        truth[f"kv/L{L}/B-"] = kv.tolist()
        if experts:
            ne = t[f"{p}.mlp.gate.weight"].shape[0]
            ex = rng.permutation(ne)
            old = {e: {k: t[f"{p}.mlp.experts.{e}.{k}.weight"] for k in ("gate_proj", "up_proj", "down_proj")}
                   for e in range(ne)}
            for new, o in enumerate(ex):
                for k, v in old[o].items():
                    t[f"{p}.mlp.experts.{new}.{k}.weight"] = v
            t[f"{p}.mlp.gate.weight"] = t[f"{p}.mlp.gate.weight"][ex]
            truth[f"experts/L{L}"] = ex.tolist()
        elif f"{p}.mlp.gate_proj.weight" in t:
            perm = rng.permutation(t[f"{p}.mlp.up_proj.weight"].shape[0])
            for k in ("gate_proj", "up_proj"):
                t[f"{p}.mlp.{k}.weight"] = t[f"{p}.mlp.{k}.weight"][perm]
            t[f"{p}.mlp.down_proj.weight"] = t[f"{p}.mlp.down_proj.weight"][:, perm]
            truth[f"ffn/L{L}/B-"] = perm.tolist()
    return DictCheckpoint(t, dict(cfg)), truth


def _rtn4(ck):
    """Symmetric 4-bit round-to-nearest per row group of 32, stored as float32 (dequantized)."""
    t = {}
    for k, v in ck.tensors.items():
        a = np.asarray(v, dtype=np.float32)
        if a.ndim == 2 and "embed" not in k and "lm_head" not in k:
            g = a.reshape(a.shape[0], -1, 32)
            s = np.abs(g).max(axis=2, keepdims=True) / 7
            s[s == 0] = 1
            a = (np.clip(np.rint(g / s), -8, 7) * s).reshape(a.shape)
        t[k] = a
    return DictCheckpoint(t, dict(ck.config))


@pytest.fixture
def master(tmp_path, key):
    k, pub = key
    ck = tiny_llama(bias=True, I=256)
    ck.save(tmp_path / "m")
    ops.mint(tmp_path / "m", tmp_path / "p", key_path=k)
    return ck, tmp_path / "p", pub


def test_pure_shuffle_is_exact_permuted(master):
    ck, pkg, pub = master
    sh, truth = _shuffle(ck)
    plain = ops.verify(sh, pkg, pub)
    assert plain["verdict"] not in ("exact", "requantized", "modified")      # addresses no longer line up
    v = ops.verify(sh, pkg, pub, permutation=True, perm_table=True)
    assert v["verdict"] == "exact_permuted" and v["exact_slots"] == v["compared_slots"]
    pm = v["permutation"]
    assert pm["adopted"] and pm["by_kind"]["ffn"]["exact"] == pm["by_kind"]["ffn"]["slots"]
    for g, order in truth.items():
        assert pm["table"].get(g, list(range(len(order)))) == order, g


def test_identity_stays_exact(master):
    ck, pkg, pub = master
    v = ops.verify(ck, pkg, pub, permutation=True)
    assert v["verdict"] == "exact" and not v["permutation"]["adopted"] and v["permutation"]["slots_moved"] == 0


def test_shuffle_then_requantize(master):
    ck, pkg, pub = master
    sh, truth = _shuffle(ck, seed=3)
    q = _rtn4(sh)
    v = ops.verify(q, pkg, pub, permutation=True, perm_table=True)
    assert v["verdict"] == "requantized_permuted" and v["mismatched_slots"] == 0
    pm = v["permutation"]
    assert pm["by_kind"]["ffn"]["sketch"] > 0 and pm["p_value_max"] < 1e-6
    for g, order in truth.items():
        assert pm["table"].get(g, list(range(len(order)))) == order, g


def test_heads_leaving_their_group_are_not_matched(master):
    ck, pkg, pub = master
    sh, _ = _shuffle(ck, seed=11, cross_group=True)
    v = ops.verify(sh, pkg, pub, permutation=True)
    assert v["verdict"] not in ("exact_permuted", "requantized_permuted")
    assert v["permutation"]["by_kind"]["head"]["unmatched"] > 0


def test_unrelated_model_not_adopted(master, tmp_path):
    ck, pkg, pub = master
    other = tiny_llama(seed=5, bias=True, I=256)
    v = ops.verify(other, pkg, pub, permutation=True)
    assert v["verdict"] == "unrelated" and not v["permutation"]["adopted"]


def test_moe_experts_shuffled_as_blocks(tmp_path, key):
    k, pub = key
    ck = tiny_llama(bias=False, moe_experts=4)
    ck.save(tmp_path / "m")
    ops.mint(tmp_path / "m", tmp_path / "p", key_path=k)
    sh, truth = _shuffle(ck, seed=2, experts=True)
    v = ops.verify(sh, tmp_path / "p", pub, permutation=True, perm_table=True)
    assert v["verdict"] == "exact_permuted"
    for ly in range(3):
        assert v["permutation"]["table"][f"experts/L{ly}"] == truth[f"experts/L{ly}"]
        assert v["permutation"]["experts"][str(ly)]["neuron_overlap_min"] == 1.0


def test_gguf_expert_slice_equals_full_dequant(tmp_path):
    gguf = pytest.importorskip("gguf")
    from aibom_n.formats import GGUFCheckpoint
    rng = np.random.default_rng(0)
    stack = rng.standard_normal((3, 8, 64)).astype(np.float32)
    w = gguf.GGUFWriter(str(tmp_path / "e.gguf"), "llama")
    w.add_block_count(1)
    w.add_head_count(1)
    w.add_embedding_length(64)
    q = gguf.quants.quantize(stack, gguf.GGMLQuantizationType.Q8_0)
    w.add_tensor("blk.0.ffn_up_exps.weight", q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    g = GGUFCheckpoint(tmp_path / "e.gguf")
    t = g.reader.tensors[0]
    full = gguf.quants.dequantize(t.data, t.tensor_type).reshape(3, 8, 64)
    for e in range(3):
        assert np.array_equal(g.f32(f"model.layers.0.mlp.experts.{e}.up_proj.weight"), full[e])
