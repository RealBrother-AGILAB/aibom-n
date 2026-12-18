import hashlib
import json
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from aibom_n import ops
from aibom_n.cli import main
from aibom_n.ledger import LEDGER_FILE, Ledger
from aibom_n.manifest import verify_package
from aibom_n.skills import import_gm, list_cards
from aibom_n.slots import SlotId, UnitType


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _gm_export(tmp_path, pkg, model_dir, foreign=False):
    """A gmauto-style aibom-n/ export: two pools (layer 1 FFN neurons), per-slot table, meta."""
    led = Ledger.read(pkg / LEDGER_FILE)
    ffn = [int(u) for u in led.slot_uid if SlotId.from_uid(int(u)).unit_type == UnitType.FFN_NEURON
           and SlotId.from_uid(int(u)).layer_id == 1]
    d = tmp_path / "gm"
    d.mkdir()
    members = ffn[:8]
    if foreign:
        members = members[:-1] + [SlotId(UnitType.FFN_NEURON, 1, 0xFFFF, 999_999).uid]
    pools = [{"pool_id": "P-L01-paren", "layer": 1, "function": "paren", "size": 8, "status": "confirmed",
              "evidence": {"d_needle_top": 0.41}, "members_slot_uid": members},
             {"pool_id": "P-L01-digit", "layer": 1, "function": "digit", "size": 4, "status": "candidate",
              "evidence": {"d_needle_top": 0.03}, "members_slot_uid": ffn[8:12]}]
    (d / "gm_pools.json").write_text(json.dumps({"spec": "test", "pools": pools}), encoding="utf-8")
    pq.write_table(pa.table({"slot_uid": np.array(sorted(ffn), dtype=np.uint64),
                             "gm_expr_usage_mean": np.ones(len(ffn), np.float32)}), d / "gm_annotations.parquet")
    weights = [{"file": f.name, "sha256": _sha(f)} for f in sorted(model_dir.glob("*.safetensors"))]
    meta = {"spec": "test", "gmauto": "0.4", "model": {"repo": "tiny", "revision": "x", "weights_sha256": weights},
            "files_sha256": {f: _sha(d / f) for f in ("gm_annotations.parquet", "gm_pools.json")}}
    (d / "gm_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return d, members


def test_import_cards_are_signed_and_tamper_evident(llama_dir, key, tmp_path):
    k, pub = key
    pkg = tmp_path / "p"
    ops.mint(llama_dir, pkg, key_path=k)
    gm, members = _gm_export(tmp_path, pkg, llama_dir)
    r = import_gm(gm, pkg, key_path=k, model_dir=llama_dir)
    assert r["cards"] == 2 and r["confirmed"] == 1 and r["weights"]["checked"]
    assert verify_package(pkg, pub)["ok"]
    cards = {c["skill_id"]: c for c in list_cards(pkg)}
    card = json.loads(open(cards["P-L01-paren"]["file"], encoding="utf-8").read())
    assert card["units_ref"]["slot_uids"] == members and len(card["units_ref"]["uris"]) == 8
    assert ops.verify(llama_dir, pkg, pub)["verdict"] == "exact"      # cards do not disturb verification
    f = pkg / "skills" / "P-L01-paren.skill.json"                       # swap a member -> signature catches it
    c = json.loads(f.read_text(encoding="utf-8"))
    c["units_ref"]["slot_uids"][0] = c["units_ref"]["slot_uids"][1]
    f.write_text(json.dumps(c), encoding="utf-8")
    assert not verify_package(pkg, pub)["ok"]


def test_import_refuses_foreign_slots_wrong_weights_and_edited_map(llama_dir, key, tmp_path):
    k, _ = key
    pkg = tmp_path / "p"
    ops.mint(llama_dir, pkg, key_path=k)
    gm, _ = _gm_export(tmp_path, pkg, llama_dir, foreign=True)
    with pytest.raises(ValueError, match="not in the package ledger"):
        import_gm(gm, pkg, key_path=k)
    shutil.rmtree(gm)
    gm, _ = _gm_export(tmp_path, pkg, llama_dir)
    other = tmp_path / "other"
    shutil.copytree(llama_dir, other)
    w = next(other.glob("*.safetensors"))
    b = bytearray(w.read_bytes()); b[-1] ^= 1; w.write_bytes(bytes(b))
    with pytest.raises(ValueError, match="weights differ"):
        import_gm(gm, pkg, key_path=k, model_dir=other)
    p = json.loads((gm / "gm_pools.json").read_text(encoding="utf-8"))
    p["pools"][0]["status"] = "confirmed!"
    (gm / "gm_pools.json").write_text(json.dumps(p), encoding="utf-8")
    with pytest.raises(ValueError, match="do not match gm_meta"):
        import_gm(gm, pkg, key_path=k)


def test_cli_skills_list(llama_dir, key, tmp_path, capsys):
    k, _ = key
    pkg = tmp_path / "p"
    ops.mint(llama_dir, pkg, key_path=k)
    gm, _ = _gm_export(tmp_path, pkg, llama_dir)
    main(["skills-import", str(gm), str(pkg), "--key", str(k), "--only-confirmed"])
    main(["skills", str(pkg)])
    out = capsys.readouterr().out
    assert "P-L01-paren" in out and "P-L01-digit" not in out.split("cards")[-1]




def test_import_refuses_a_map_of_a_different_model_with_overlapping_addresses(llama_dir, key, tmp_path):
    """A map of a narrower model has addresses that all exist in a wider one; per-layer counts must catch it."""
    k, _ = key
    pkg = tmp_path / "p"
    ops.mint(llama_dir, pkg, key_path=k)
    gm, _ = _gm_export(tmp_path, pkg, llama_dir)
    t = pq.read_table(gm / "gm_annotations.parquet")
    half = t.slice(0, t.num_rows // 2)                                   # "model" with half the FFN width in layer 1
    pq.write_table(half, gm / "gm_annotations.parquet")
    meta = json.loads((gm / "gm_meta.json").read_text(encoding="utf-8"))
    meta["files_sha256"]["gm_annotations.parquet"] = _sha(gm / "gm_annotations.parquet")
    (gm / "gm_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="does not cover this package"):
        import_gm(gm, pkg, key_path=k)
    shutil.rmtree(gm)
    gm, _ = _gm_export(tmp_path, pkg, llama_dir)
    r = import_gm(gm, pkg, key_path=k, model_dir=llama_dir)
    card = json.loads((pkg / "skills" / "P-L01-paren.skill.json").read_text(encoding="utf-8"))
    assert r["weights"]["checked"] and card["source"]["binding"] == "weights"
