"""SEC3 (dev30): a neuron switched off before quantization must not pass as the recorded slot."""
import gguf
import numpy as np
import pytest

from aibom_n import cli, ops, siblings
from aibom_n.slots import SlotId, UnitType
from aibom_n.tensors import DictCheckpoint

from conftest import tiny_llama, tiny_neox
from test_formats import _write_gguf

Q8, Q4 = gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.Q4_0
UID = lambda i, layer=1: SlotId(UnitType.FFN_NEURON, layer, 0xFFFF, i).uid
DOWN = "model.layers.1.mlp.down_proj.weight"


@pytest.fixture
def pkg(tmp_path):
    ck = tiny_llama(bias=False)
    ck.save(tmp_path / "m")
    ops.mint(tmp_path / "m", tmp_path / "p", name="m")
    return tmp_path / "p"


def _gguf(tmp_path, edit=None, quant=Q8):
    ck = tiny_llama(bias=False)
    if edit:
        edit(ck.tensors)
    _write_gguf(ck, tmp_path / "q.gguf", quant=quant)
    return tmp_path / "q.gguf"


@pytest.mark.parametrize("quant", [Q8, Q4])
def test_clean_copy_is_requantized_without_flags(pkg, tmp_path, quant):
    r = ops.verify(_gguf(tmp_path, quant=quant), pkg)
    assert r["verdict"] == "requantized" and r["altered_slots"] == r["mismatched_slots"] == r["uncertain_slots"] == 0
    assert r["siblings"]["basis"] == "canonical" and r["siblings"]["judged_slots"] > 0


@pytest.mark.parametrize("quant", [Q8, Q4])
@pytest.mark.parametrize("part, axis", [("down_proj", 1), ("up_proj", 0), ("gate_proj", 0)])
def test_every_switched_off_neuron_is_flagged(pkg, tmp_path, quant, part, axis):
    ids = list(range(0, 96, 8))

    def off(t):
        w = t[f"model.layers.1.mlp.{part}.weight"]
        w[(slice(None), ids) if axis else ids] = 0
    r = ops.verify(_gguf(tmp_path, off, quant), pkg, list_max=1000)
    want = {str(SlotId.from_uid(UID(i))) for i in ids}
    assert {f["slot"] for f in r["flagged"]} == want
    assert r["verdict"] != "requantized" and r["altered_slots"] + r["uncertain_slots"] + r["mismatched_slots"] >= len(ids)


def test_report_names_altered_slots(pkg, tmp_path, capsys):
    f = _gguf(tmp_path, lambda t: t[DOWN].__setitem__((slice(None), 5), 0))
    r = ops.verify(f, pkg)
    assert r["altered_slots"] == r["mismatched_slots"] == 1 and r["uncertain_slots"] == 0
    assert [(x["slot"], x["state"]) for x in r["flagged"]] == [(str(SlotId.from_uid(UID(5))), "altered")]
    cli.main(["verify", str(f), str(pkg)])
    assert "altered" in capsys.readouterr().out


def test_same_precision_copy_keeps_its_verdict(pkg, tmp_path):
    """Exact fingerprints already name the slot there."""
    ck = tiny_llama(bias=False)
    ck.tensors[DOWN][:, 5] = 0
    r = ops.verify(ck, pkg)
    assert "siblings" not in r and r["exact_slots"] < r["compared_slots"] and any("U5" in s for s in r["non_exact"])


@pytest.mark.parametrize("make, name, state", [(lambda: tiny_llama(bias=False), DOWN, "uncertain"),
                                               (tiny_neox, "gpt_neox.layers.1.mlp.dense_4h_to_h.weight", "near_dead")])
def test_weak_output_zeroed_by_quantization_is_not_called_altered(tmp_path, make, name, state):
    """INT4 can zero a very small output column. It is reported, but it does not turn the verdict."""
    ck = make()
    ck.tensors[name][:, 7] *= 1e-4
    ck.save(tmp_path / "m")
    ops.mint(tmp_path / "m", tmp_path / "p", name="m")
    ck.tensors[name][:, 7] = 0
    q = {n: (w.astype(np.float32).astype(np.float16) if w.ndim == 2 else w) for n, w in ck.tensors.items()}
    r = ops.verify(DictCheckpoint(q, ck.config), tmp_path / "p", list_max=1000)
    flagged = {x["slot"]: x["state"] for x in r["flagged"]}
    slot = str(SlotId.from_uid(UID(7)))
    if state == "uncertain":
        assert flagged.get(slot) == "uncertain"
    else:                                                   # near-dead slots are counted, not listed
        assert slot not in flagged and r["low_energy_slots"] >= 1
    assert r["mismatched_slots"] == 0 and r["verdict"] == "requantized"


def test_ledger_without_canonical_column_uses_the_plain_one(tmp_path):
    ck = tiny_llama(bias=False)
    ck.save(tmp_path / "m")
    ops.mint(tmp_path / "m", tmp_path / "p", name="m", with_canonical=False)
    r = ops.verify(_gguf(tmp_path, lambda t: t[DOWN].__setitem__((slice(None), 5), 0)), tmp_path / "p")
    assert r["siblings"]["basis"] == "plain" and [f["slot"] for f in r["flagged"]] == [str(SlotId.from_uid(UID(5)))]


def test_compare_limits():
    n = 1000
    keys = np.full(n, (1 << 28) | 3)
    d, l = np.full(n, 1e-4), np.zeros(n)
    d[:4], l[4:7] = [0.004, 0.006, 0.019, 0.021], [0.07, 0.1, -0.2]
    same, altered, coarse = siblings.compare(d, l, keys)
    assert same[:7].tolist() == [True, False, False, False, True, False, False]
    assert altered[:7].tolist() == [False, False, False, True, False, False, True] and not coarse.any()
    assert siblings.compare(np.full(n, 0.02), l, keys)[2].all()
    # a layer whose norms all moved together is judged against its own middle
    assert siblings.compare(d[10:], np.full(n - 10, 0.05), keys[10:])[0].all()


def test_small_groups_take_the_medians_of_their_type():
    keys = np.repeat((3 << 28) + np.arange(10), 2)
    d = np.full(20, 1e-4)
    d[:2] = 0.1                                             # both slots of one tiny group
    same, altered, coarse = siblings.compare(d, np.zeros(20), keys)
    assert altered[:2].all() and same[2:].all() and not coarse.any()
    assert all(len(x) == 0 for x in siblings.compare(np.zeros(0), np.zeros(0), np.zeros(0, np.int64)))
