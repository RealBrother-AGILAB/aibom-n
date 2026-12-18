import json
import shutil

import ml_dtypes
import numpy as np
import pytest

from aibom_n import ops
from aibom_n.arch import plan
from aibom_n.ledger import Ledger
from aibom_n.manifest import generate_key, verify_package
from aibom_n.quantsim import quantize
from aibom_n.slots import DENSE_BLOCK, SlotId, Status, UnitType, make_uri, pack, parse_uri
from aibom_n.tensors import Checkpoint, DictCheckpoint, save_safetensors

from conftest import tiny_llama, tiny_neox


# ---- slots ------------------------------------------------------------------

def test_pack_roundtrip_and_bounds():
    s = SlotId(UnitType.FFN_NEURON, 15, 42, 819)
    assert SlotId.from_uid(s.uid) == s
    assert pack(1, 0, 0, 0) == 1 << 60          # the v0.1 skill-card example uid
    with pytest.raises(ValueError):
        pack(1, 4096, 0, 0)
    with pytest.raises(ValueError):
        pack(16, 0, 0, 0)


def test_uri_roundtrip_requires_16_byte_origin():
    s = SlotId(UnitType.ATTN_HEAD, 3, DENSE_BLOCK, 7)
    origin = "9f84c2a1e07b3d12c409" + "0" * 44
    uri = make_uri(origin, s)
    assert uri == "aibom://" + origin[:32] + "/head/L3/B65535/U7"
    o, back = parse_uri(uri)
    assert back == s and len(o) == 32
    with pytest.raises(ValueError):
        make_uri("9f84c2a1e07b3d12", s)          # the v0.1 example's 8-byte hash is rejected


# ---- architecture -------------------------------------------------------------

@pytest.mark.parametrize("ck", [tiny_llama(), tiny_neox(), tiny_llama(moe_experts=3, bias=False)])
def test_plan_covers_every_parameter_once(ck):
    p = plan(ck)
    total = sum(int(np.prod(ck.shape(n))) for n in ck.names())
    covered = sum(g.matrix(ck).size for g in p.groups)
    assert covered == total
    uids = [s.uid for s in p.slot_ids()]
    assert len(uids) == len(set(uids))


def test_matrix_write_roundtrip():
    ck = DictCheckpoint.load(tiny_llama(), np.float32)
    before = {n: a.copy() for n, a in ck.tensors.items()}
    for g in plan(ck).groups:
        g.write_matrix(ck.tensors, g.matrix(ck))
    for n in before:
        assert np.array_equal(before[n], ck.tensors[n])


def test_moe_router_and_expert_blocks():
    p = plan(tiny_llama(moe_experts=3, bias=False))
    assert p.architecture == "moe"
    routers = [s for s in p.slot_ids() if s.unit_type == UnitType.ROUTER_ROW]
    assert {s.block_id for s in routers} == {0, 1, 2}
    ffn_blocks = {s.block_id for s in p.slot_ids() if s.unit_type == UnitType.FFN_NEURON}
    assert ffn_blocks == {0, 1, 2}


# ---- ledger & package -----------------------------------------------------------

def test_ledger_roundtrip(tmp_path):
    n = 5
    led = Ledger(np.arange(n, dtype=np.uint64)[::-1].copy(), np.ones(n, np.uint8), np.zeros(n, np.uint16),
                 weight_fp_b3=[bytes([i] * 8) for i in range(n)],
                 sketch=np.arange(n * 32, dtype=np.int64).reshape(n, 32).astype(np.int8),
                 norm_f16=np.linspace(0.5, 2, n).astype(np.float16)).sorted()
    led.write(tmp_path / "l.parquet")
    back = Ledger.read(tmp_path / "l.parquet")
    assert np.array_equal(back.slot_uid, np.arange(n))
    assert back.weight_fp_b3 == led.weight_fp_b3
    assert np.array_equal(back.sketch, led.sketch)
    assert np.array_equal(back.norm_f16, led.norm_f16)


def test_package_signature_and_tamper(llama_dir, key, tmp_path):
    k, pub = key
    pkg = tmp_path / "p.aibom"
    ops.mint(llama_dir, pkg, key_path=k, license="Apache-2.0")
    assert verify_package(pkg, pub)["ok"]
    # wrong trusted key
    assert not verify_package(pkg, generate_key(tmp_path / "other.key"))["ok"]
    # flip one ledger byte
    t = tmp_path / "t1"
    shutil.copytree(pkg, t)
    b = bytearray((t / "ledger.parquet").read_bytes())
    b[100] ^= 1
    (t / "ledger.parquet").write_bytes(bytes(b))
    r = verify_package(t, pub)
    assert not r["ok"] and "hash mismatch: ledger.parquet" in r["file_errors"]
    # edit the manifest -> signature breaks
    t2 = tmp_path / "t2"
    shutil.copytree(pkg, t2)
    m = json.loads((t2 / "manifest.json").read_text(encoding="utf-8"))
    m["model"]["license"] = "MIT"
    (t2 / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    assert not verify_package(t2, pub)["signature_valid"]
    # smuggle an extra file in
    t3 = tmp_path / "t3"
    shutil.copytree(pkg, t3)
    (t3 / "extra.bin").write_bytes(b"x")
    assert "unpinned file: extra.bin" in verify_package(t3, pub)["file_errors"]


# ---- verify / diff ------------------------------------------------------------------

def test_verify_exact_and_requantized(llama_dir, key, tmp_path):
    k, pub = key
    pkg = tmp_path / "p"
    ops.mint(llama_dir, pkg, key_path=k)
    assert ops.verify(llama_dir, pkg, pub)["verdict"] == "exact"
    for scheme in ("fp8_e4m3", "int4_g32"):
        v = ops.verify(quantize(Checkpoint(llama_dir), scheme), pkg, pub)
        assert v["verdict"] == "requantized", (scheme, v)
        assert v["mismatched_slots"] == 0


def test_verify_one_bit_is_modified_and_located(llama_dir, key, tmp_path):
    k, pub = key
    pkg = tmp_path / "p"
    ops.mint(llama_dir, pkg, key_path=k)
    ck = DictCheckpoint.load(Checkpoint(llama_dir), ml_dtypes.bfloat16)
    flat = ck.tensors["model.layers.1.mlp.up_proj.weight"].reshape(-1)
    flat[5 * 64 + 3: 5 * 64 + 4].view(np.uint16)[...] ^= 1      # neuron 5 of layer 1
    v = ops.verify(ck, pkg, pub)
    assert v["verdict"] == "modified"
    assert v["non_exact"] == ["ffn/L1/B-/U5"]


def test_verify_finds_foreign_neurons_after_int4(llama_dir, key, tmp_path):
    k, pub = key
    pkg = tmp_path / "p"
    ops.mint(llama_dir, pkg, key_path=k)
    ck = DictCheckpoint.load(Checkpoint(llama_dir), np.float32)
    donor = DictCheckpoint.load(tiny_llama(seed=99), np.float32)
    g = next(x for x in plan(ck).groups if x.unit_type == UnitType.FFN_NEURON and x.layer == 2)
    gd = next(x for x in plan(donor).groups if x.unit_type == UnitType.FFN_NEURON and x.layer == 2)
    m = g.matrix(ck)
    m[[3, 40, 77]] = gd.matrix(donor)[[3, 40, 77]]
    g.write_matrix(ck.tensors, m)
    v = ops.verify(quantize(ck, "int4_g32"), pkg, pub)
    assert v["verdict"] == "partially_foreign"
    bad = sorted(f["slot"] for f in v["flagged"] if f["state"] == "mismatch")
    assert bad == ["ffn/L2/B-/U3", "ffn/L2/B-/U40", "ffn/L2/B-/U77"]


def test_verify_unrelated(llama_dir, key, tmp_path):
    k, pub = key
    pkg = tmp_path / "p"
    ops.mint(llama_dir, pkg, key_path=k)
    assert ops.verify(tiny_llama(seed=5), pkg, pub)["verdict"] == "unrelated"


def test_diff_identical_localized_diffuse():
    a = tiny_llama(layers=4)
    assert ops.diff(a, a)["verdict"] == "identical"
    b = DictCheckpoint.load(a, np.float32)
    w = b.tensors["model.layers.2.mlp.down_proj.weight"]
    rng = np.random.default_rng(1)
    w += 0.01 * np.outer(rng.standard_normal(w.shape[0]), rng.standard_normal(w.shape[1]))
    d = ops.diff(a, b)
    assert d["verdict"] == "localized" and next(iter(d["change_share_by_layer"])) == "2"
    c = DictCheckpoint.load(a, np.float32)
    for n_, t in c.tensors.items():
        t += 1e-3 * rng.standard_normal(t.shape)
    assert ops.diff(a, c)["verdict"] == "diffuse"




def test_unknown_arch_single_bit_change_is_modified_not_unrelated(tmp_path, key):
    """Models the planner does not recognise get tensor-level slots only; the match share must
    then be taken over those, or one changed bit reads as an unrelated model."""
    k, pub = key
    rng = np.random.default_rng(5)
    t = {f"blk.{i}.mix.weight": rng.standard_normal((16, 16)).astype(np.float32) for i in range(4)}
    m = tmp_path / "m"; m.mkdir(); save_safetensors(t, m / "model.safetensors")
    ops.mint(m, tmp_path / "p", key_path=k)
    t2 = {n: x.copy() for n, x in t.items()}
    t2["blk.2.mix.weight"][3, 3] = np.nextafter(t2["blk.2.mix.weight"][3, 3], np.float32(9))
    m2 = tmp_path / "m2"; m2.mkdir(); save_safetensors(t2, m2 / "model.safetensors")
    v = ops.verify(m2, tmp_path / "p", pub)
    assert v["verdict"] == "modified" and v["exact_slots"] == 3
    assert v["match_share_basis"].startswith("tensor slots")


def test_dropped_rope_buffers_are_not_a_structure_change(tmp_path, key):
    """GGUF and other converters drop RoPE inv_freq buffers (recomputed at load). Llama-2-7B: 32 of them."""
    k, pub = key
    ck = DictCheckpoint.load(tiny_llama(), np.float32)
    for L in range(2):
        ck.tensors[f"model.layers.{L}.self_attn.rotary_emb.inv_freq"] = np.linspace(1, 0.01, 8).astype(np.float32)
    m = tmp_path / "m"; ck.save(m)
    ops.mint(m, tmp_path / "p", key_path=k)
    t2 = {n: a for n, a in ck.tensors.items() if "inv_freq" not in n}
    m2 = tmp_path / "m2"; DictCheckpoint(t2, ck.config).save(m2)
    v = ops.verify(m2, tmp_path / "p", pub)
    assert v["verdict"] == "exact" and v["derived_buffers_absent"] == 2 and v["missing_slots"] == 0


def test_float64_cut_to_float32_is_not_exact(tmp_path, key):
    k, pub = key
    rng = np.random.default_rng(6)
    t = {"a.weight": rng.standard_normal((8, 8)).astype(np.float32), "b.scale": rng.standard_normal(8)}
    m = tmp_path / "m"; m.mkdir(); save_safetensors(t, m / "model.safetensors")
    ops.mint(m, tmp_path / "p", key_path=k)
    t2 = {"a.weight": t["a.weight"], "b.scale": t["b.scale"].astype(np.float32)}
    m2 = tmp_path / "m2"; m2.mkdir(); save_safetensors(t2, m2 / "model.safetensors")
    assert ops.verify(m2, tmp_path / "p", pub)["verdict"] == "requantized"


def test_near_dead_slot_crushed_by_quantization_is_not_foreign(tmp_path, key):
    """OLMoE layer 0 has neurons ~100x below their expert's median norm; INT4 can zero their
    down_proj column. That is reported as low-energy, not as a foreign slot. A normal-sized
    neuron swapped into such a slot is still caught (its norm grows)."""
    k, pub = key
    ck = DictCheckpoint.load(tiny_llama(), np.float32)
    g = next(x for x in plan(ck).groups if x.unit_type == UnitType.FFN_NEURON and x.layer == 0)
    m = g.matrix(ck)
    m[7] *= 0.002                                  # near-dead neuron
    g.write_matrix(ck.tensors, m)
    d = tmp_path / "m"
    DictCheckpoint({n: a.astype(ml_dtypes.bfloat16) for n, a in ck.tensors.items()}, ck.config).save(d)
    ops.mint(d, tmp_path / "p", key_path=k)
    crushed = DictCheckpoint.load(Checkpoint(d), np.float32)
    mc = g.matrix(crushed)
    mc[7, -64:] = 0                                # quantizer zeroed its output column
    g.write_matrix(crushed.tensors, mc)
    v = ops.verify(crushed, tmp_path / "p", pub)
    assert v["low_energy_slots"] == 1 and v["mismatched_slots"] == 0 and v["verdict"] == "requantized"
    swapped = DictCheckpoint.load(Checkpoint(d), np.float32)
    ms = g.matrix(swapped)
    ms[7] = ms[8] * 1.3                            # a full-size neuron put into the dead slot
    g.write_matrix(swapped.tensors, ms)
    v = ops.verify(swapped, tmp_path / "p", pub)
    assert v["mismatched_slots"] == 1 and v["low_energy_slots"] == 0


def test_nonfinite_constants_sketch_deterministically_and_neox_masks_are_derived(tmp_path, key):
    """Pythia stores attention.masked_bias = -inf and a uint8 causal mask; converters drop both."""
    import numpy as np
    from aibom_n.fingerprint import sketch
    from conftest import tiny_neox
    s, n = sketch(np.array([[-np.inf, 1.0, np.nan]], dtype=np.float32))
    assert s.dtype == np.int8 and np.isfinite(n).all()
    assert (s == sketch(np.array([[0.0, 1.0, 0.0]], dtype=np.float32))[0]).all()
    k, pub = key
    ck = tiny_neox()
    for L in range(2):
        ck.tensors[f"gpt_neox.layers.{L}.attention.masked_bias"] = np.array(-np.inf, dtype=np.float32)
        ck.tensors[f"gpt_neox.layers.{L}.attention.bias"] = np.tril(np.ones((1, 1, 8, 8), dtype=np.uint8))
    ck.save(tmp_path / "m")
    ops.mint(tmp_path / "m", tmp_path / "p", key_path=k)
    assert ops.verify(tmp_path / "m", tmp_path / "p", pub)["verdict"] == "exact"
    for L in range(2):
        del ck.tensors[f"gpt_neox.layers.{L}.attention.masked_bias"], ck.tensors[f"gpt_neox.layers.{L}.attention.bias"]
    ck.save(tmp_path / "c")
    v = ops.verify(tmp_path / "c", tmp_path / "p", pub)
    assert v["derived_buffers_absent"] == 4 and v["missing_slots"] == 0 and v["verdict"] == "exact"
