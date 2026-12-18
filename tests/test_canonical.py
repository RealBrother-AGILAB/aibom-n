"""Canonical v1 sketches (scale-folding invariant) and the explicit tied-head rule (dev13, PUB1c)."""
import numpy as np
import pytest

from aibom_n import canonical, ops
from aibom_n.arch import plan
from aibom_n.ledger import Ledger
from aibom_n.quantsim import quantize
from aibom_n.slots import UnitType
from aibom_n.tensors import DictCheckpoint

from conftest import tiny_llama


def _master(seed=0, nkv=2, layers=3):
    ck = DictCheckpoint.load(tiny_llama(seed=seed, nkv=nkv, layers=layers), np.float32)
    rng = np.random.default_rng(seed + 100)
    for n in ck.names():                                 # realistic (non-unit) norm weights
        if n.endswith("layernorm.weight"):
            ck.tensors[n] = rng.uniform(0.5, 1.5, ck.tensors[n].shape).astype(np.float32)
    return ck


def _bf16(ck):
    import ml_dtypes
    return DictCheckpoint({n: v.astype(ml_dtypes.bfloat16) for n, v in ck.tensors.items()}, dict(ck.config))


def _fold(ck, seed=20261216):
    """AWQ-style folding: same function, different weights (float32)."""
    f = DictCheckpoint.load(ck, np.float32)
    rng = np.random.default_rng(seed)
    cfg = f.config
    nh, nkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    for L in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{L}"
        t = f.tensors
        H = t[f"{p}.input_layernorm.weight"].shape[0]
        sa = np.exp(rng.uniform(-np.log(2), np.log(2), H)).astype(np.float32)
        t[f"{p}.input_layernorm.weight"] /= sa
        for x in ("q_proj", "k_proj", "v_proj"):
            t[f"{p}.self_attn.{x}.weight"] *= sa[None, :]
        sf = np.exp(rng.uniform(-np.log(2), np.log(2), H)).astype(np.float32)
        t[f"{p}.post_attention_layernorm.weight"] /= sf
        t[f"{p}.mlp.gate_proj.weight"] *= sf[None, :]
        t[f"{p}.mlp.up_proj.weight"] *= sf[None, :]
        I = t[f"{p}.mlp.up_proj.weight"].shape[0]
        su = np.exp(rng.uniform(-np.log(2), np.log(2), I)).astype(np.float32)
        t[f"{p}.mlp.up_proj.weight"] /= su[:, None]
        t[f"{p}.mlp.down_proj.weight"] *= su[None, :]
        if nkv == nh:                                    # v -> o folding only when the shapes allow it
            V = t[f"{p}.self_attn.v_proj.weight"].shape[0]
            sv = np.exp(rng.uniform(-np.log(2), np.log(2), V)).astype(np.float32)
            t[f"{p}.self_attn.v_proj.weight"] /= sv[:, None]
            if f"{p}.self_attn.v_proj.bias" in t:
                t[f"{p}.self_attn.v_proj.bias"] /= sv
            t[f"{p}.self_attn.o_proj.weight"] *= sv[None, :]
    return f


def test_canonical_is_invariant_to_folding():
    ck = _master()
    fo = _fold(ck)
    for g, gf in zip(plan(ck).groups, plan(fo).groups):
        a = canonical.canonical_matrix(g, g.matrix(ck), ck)
        b = canonical.canonical_matrix(gf, gf.matrix(fo), fo)
        assert np.allclose(a, b, rtol=1e-4, atol=1e-6), (g.unit_type, g.layer, g.parts[0].name)


@pytest.mark.parametrize("nkv", [2, 4])
def test_folded_int4_release_is_requantized(key, tmp_path, nkv):
    k, pub = key
    ck = DictCheckpoint.load(_bf16(_master(nkv=nkv)), np.float32)
    d = tmp_path / "m"
    _bf16(ck).save(d)
    pkg = tmp_path / "p"
    ops.mint(d, pkg, key_path=k)
    assert Ledger.read(pkg / "ledger.parquet").sketch_c is not None
    folded = quantize(_fold(ck), "int4_g32")
    v = ops.verify(folded, pkg, pub)
    assert v["verdict"] == "requantized"
    assert v["mismatched_slots"] == 0
    assert v["canonical"]["matched_only_canonical"] > 0
    # without the canonical column the same release is not recognised
    pkg0 = tmp_path / "p0"
    ops.mint(d, pkg0, key_path=k, with_canonical=False)
    v0 = ops.verify(folded, pkg0, pub)
    assert "canonical" not in v0 and v0["verdict"] != "requantized"


def test_canonical_keeps_foreign_neurons_foreign(key, tmp_path):
    k, pub = key
    ck = DictCheckpoint.load(_bf16(_master()), np.float32)
    d = tmp_path / "m"
    _bf16(ck).save(d)
    pkg = tmp_path / "p"
    ops.mint(d, pkg, key_path=k)
    fo = _fold(ck)
    donor = _fold(_master(seed=99))
    g = next(x for x in plan(fo).groups if x.unit_type == UnitType.FFN_NEURON and x.layer == 2)
    gd = next(x for x in plan(donor).groups if x.unit_type == UnitType.FFN_NEURON and x.layer == 2)
    m = g.matrix(fo)
    m[[3, 40, 77]] = gd.matrix(donor)[[3, 40, 77]]
    g.write_matrix(fo.tensors, m)
    v = ops.verify(quantize(fo, "int4_g32"), pkg, pub)
    assert v["verdict"] == "partially_foreign"
    bad = sorted(f["slot"] for f in v["flagged"] if f["state"] == "mismatch")
    assert bad == ["ffn/L2/B-/U3", "ffn/L2/B-/U40", "ffn/L2/B-/U77"]


def test_unrelated_stays_unrelated(key, tmp_path):
    k, pub = key
    d = tmp_path / "m"
    _master().save(d)
    pkg = tmp_path / "p"
    ops.mint(d, pkg, key_path=k)
    assert ops.verify(_fold(_master(seed=5)), pkg, pub)["verdict"] == "unrelated"


def _tied(ck):
    t = dict(ck.tensors)
    t.pop("lm_head.weight")
    return DictCheckpoint(t, {**ck.config, "tie_word_embeddings": True})


def test_explicit_copy_of_tied_head_is_not_a_new_part(key, tmp_path):
    k, pub = key
    master = _tied(_master())
    d = tmp_path / "m"
    master.save(d)
    pkg = tmp_path / "p"
    ops.mint(d, pkg, key_path=k)
    rel = DictCheckpoint(dict(master.tensors), dict(master.config))
    rel.tensors["lm_head.weight"] = rel.tensors["model.embed_tokens.weight"].copy()
    v = ops.verify(rel, pkg, pub)
    assert v["extra_slots"] == 0 and v["tied_head_explicit"] == 1 and v["verdict"] == "exact"
    other = DictCheckpoint(dict(master.tensors), dict(master.config))
    other.tensors["lm_head.weight"] = np.random.default_rng(7).standard_normal(
        other.tensors["model.embed_tokens.weight"].shape).astype(np.float32)
    v2 = ops.verify(other, pkg, pub)
    assert v2["extra_slots"] == 1 and v2["tied_head_explicit"] == 0 and v2["verdict"] == "structure_changed"


# dev14 (PUB1d): releases whose format carries no tie_word_embeddings key (GGUF) use the master's recorded value
def _nokey(ck):
    cfg = {k: v for k, v in ck.config.items() if k != "tie_word_embeddings"}
    return DictCheckpoint(dict(ck.tensors), cfg)


def test_master_records_tie_flag(key, tmp_path):
    k, _ = key
    master = _tied(_master())
    d = tmp_path / "m"
    master.save(d)
    ops.mint(d, tmp_path / "p", key_path=k)
    import json
    m = json.loads((tmp_path / "p" / "manifest.json").read_text(encoding="utf-8"))
    assert m["model"]["tie_word_embeddings"] is True


def test_tied_head_copy_without_config_key_uses_master_value(key, tmp_path):
    k, pub = key
    master = _tied(_master())
    d = tmp_path / "m"
    master.save(d)
    pkg = tmp_path / "p"
    ops.mint(d, pkg, key_path=k)
    rel = _nokey(master)
    rel.tensors["lm_head.weight"] = rel.tensors["model.embed_tokens.weight"].copy()
    v = ops.verify(rel, pkg, pub)
    assert v["extra_slots"] == 0 and v["tied_head_explicit"] == 1 and v["tie_source"] == "master"
    assert v["verdict"] == "exact"
    other = _nokey(master)                                # a different head is still a new part
    other.tensors["lm_head.weight"] = np.random.default_rng(7).standard_normal(
        other.tensors["model.embed_tokens.weight"].shape).astype(np.float32)
    v2 = ops.verify(other, pkg, pub)
    assert v2["extra_slots"] == 1 and v2["verdict"] == "structure_changed"


def test_candidate_saying_untied_is_not_overridden(key, tmp_path):
    k, pub = key
    master = _tied(_master())
    d = tmp_path / "m"
    master.save(d)
    pkg = tmp_path / "p"
    ops.mint(d, pkg, key_path=k)
    rel = DictCheckpoint(dict(master.tensors), {**master.config, "tie_word_embeddings": False})
    rel.tensors["lm_head.weight"] = rel.tensors["model.embed_tokens.weight"].copy()
    v = ops.verify(rel, pkg, pub)
    assert v["extra_slots"] == 1 and v["tied_head_explicit"] == 0 and v["verdict"] == "structure_changed"


def test_ledger_without_recorded_flag_keeps_dev13_behaviour(key, tmp_path):
    """A dev13 ledger (no manifest flag) and a key-less release: the copy is not excused."""
    k, pub = key
    master = _nokey(_tied(_master()))
    d = tmp_path / "m"
    master.save(d)
    pkg = tmp_path / "p"
    ops.mint(d, pkg, key_path=k)
    rel = _nokey(master)
    rel.tensors["lm_head.weight"] = rel.tensors["model.embed_tokens.weight"].copy()
    v = ops.verify(rel, pkg, pub)
    assert v["extra_slots"] == 1 and v["verdict"] == "structure_changed"
