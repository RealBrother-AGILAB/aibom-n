"""End-to-end scenarios on real public checkpoints.

usage: python bench/scenarios.py MODELS_DIR WORK_DIR > results.json
MODELS_DIR must hold SmolLM2-135M, SmolLM2-135M-Instruct, SmolLM-135M, pythia-14m.
"""
import json
import sys
import time
from pathlib import Path

import ml_dtypes
import numpy as np
import yaml

from aibom_n import ops
from aibom_n.arch import plan
from aibom_n.manifest import generate_key, verify_package
from aibom_n.mergekit import from_mergekit
from aibom_n.quantsim import SCHEMES, quantize
from aibom_n.report import cyclonedx, lineage
from aibom_n.slots import SlotId, UnitType
from aibom_n.tensors import Checkpoint, DictCheckpoint

models, work = Path(sys.argv[1]), Path(sys.argv[2])
work.mkdir(parents=True, exist_ok=True)
R: dict = {}
log = lambda *a: print(*a, file=sys.stderr, flush=True)

key = work / "publisher.key"
pub = generate_key(key)
base_dir = models / "SmolLM2-135M"
pkg = work / "smollm2.aibom"
log("mint")
R["mint_smollm2"] = ops.mint(base_dir, pkg, "SmolLM2-135M", "Apache-2.0", key)
R["mint_smollm2_nosketch"] = ops.mint(base_dir, work / "smollm2_nosketch.aibom", "SmolLM2-135M", "Apache-2.0",
                                      key, with_sketch=False)
R["mint_pythia"] = ops.mint(models / "pythia-14m", work / "pythia.aibom", "pythia-14m", "Apache-2.0", key)

base = Checkpoint(base_dir)

# 1. re-quantized copies -------------------------------------------------------
log("quantized copies")
R["quantized"] = {}
for s in SCHEMES:
    v = ops.verify(quantize(base, s), pkg, pub)
    R["quantized"][s] = {k: v[k] for k in ("verdict", "exact_slots", "matched_slots", "uncertain_slots",
                                           "mismatched_slots", "sketch_cosine_min", "sketch_cosine_median")}

# 2. foreign neurons transplanted, then served in INT4 -------------------------
log("transplant")
donor = Checkpoint(models / "SmolLM-135M")
mod = DictCheckpoint.load(base)
dmod = DictCheckpoint.load(donor)
pb, pd = plan(mod), plan(dmod)
rng = np.random.default_rng(7)
planted = set()
for layer, n in ((10, 20), (20, 5)):
    g = next(x for x in pb.groups if x.unit_type == UnitType.FFN_NEURON and x.layer == layer)
    gd = next(x for x in pd.groups if x.unit_type == UnitType.FFN_NEURON and x.layer == layer)
    m, md = g.matrix(mod), gd.matrix(dmod)
    idx = rng.choice(g.count, n, replace=False)
    m[idx] = md[rng.choice(gd.count, n, replace=False)]
    g.write_matrix(mod.tensors, m)
    planted |= {g.slot_ids[i].uid for i in idx}
served = quantize(mod, "int4_g128")
v = ops.verify(served, pkg, pub, list_max=10_000)
from aibom_n.slots import parse_uri
flag_uids = set()
for f in v["flagged"]:
    if f["state"] == "mismatch":
        flag_uids.add(parse_uri(f["uri"])[1].uid)
tp = len(flag_uids & planted)
R["transplant_int4"] = {"planted": len(planted), "flagged_mismatch": len(flag_uids), "true_positive": tp,
                        "precision": tp / max(len(flag_uids), 1), "recall": tp / len(planted),
                        "verdict": v["verdict"], "mismatch_by_layer": v["mismatch_by_layer"],
                        "uncertain_slots": v["uncertain_slots"]}
d = ops.diff(base, mod)
R["transplant_diff"] = {k: d[k] for k in ("verdict", "finding", "changed_slots", "slots_for_90pct_change")}
del dmod, served, donor

# 3. ROME-like rank-1 edit ----------------------------------------------------
log("rank-1 edit")
rome = DictCheckpoint.load(base)
W = rome.tensors["model.layers.15.mlp.down_proj.weight"]
u = rng.standard_normal(W.shape[0]).astype(np.float32)
vv = rng.standard_normal(W.shape[1]).astype(np.float32)
delta = np.outer(u, vv)
delta *= 0.02 * np.linalg.norm(W) / np.linalg.norm(delta)
W += delta
rome.tensors["model.layers.15.mlp.down_proj.weight"] = W.astype(ml_dtypes.bfloat16).astype(np.float32)
d = ops.diff(base, rome, top=5)
R["rank1_edit_diff"] = {k: d[k] for k in ("verdict", "finding", "changed_fraction", "change_share_by_layer")}
R["rank1_edit_diff"]["change_share_by_layer"] = dict(list(d["change_share_by_layer"].items())[:3])
del rome, mod

# 4. Tier 1: smallest possible tamper and one training-like step --------------
log("tier1")
one = DictCheckpoint.load(base, dtype=ml_dtypes.bfloat16)
t = one.tensors["model.layers.7.self_attn.v_proj.weight"]
flat = t.reshape(-1)
bits = flat[1234:1235].view(np.uint16)
bits ^= 1                                   # flip the lowest mantissa bit of one parameter
v1 = ops.verify(one, pkg, pub)
R["tier1_one_bit"] = {"verdict": v1["verdict"], "non_exact_slots": v1["compared_slots"] - v1["exact_slots"],
                      "sketch_mismatches": v1["mismatched_slots"]}
step = DictCheckpoint.load(base, dtype=np.float32)
for n_, a in step.tensors.items():
    a += (1e-4 * np.abs(a).mean()) * rng.standard_normal(a.shape).astype(np.float32)
    step.tensors[n_] = a.astype(ml_dtypes.bfloat16)
v2 = ops.verify(step, pkg, pub)
R["tier1_noise_step"] = {"verdict": v2["verdict"], "exact_slots": v2["exact_slots"],
                         "compared": v2["compared_slots"]}

# 5. package tampering --------------------------------------------------------
log("package tamper")
import shutil
tam = work / "tampered.aibom"
shutil.copytree(pkg, tam, dirs_exist_ok=True)
lb = bytearray((tam / "ledger.parquet").read_bytes())
lb[len(lb) // 2] ^= 0xFF
(tam / "ledger.parquet").write_bytes(bytes(lb))
R["tamper_ledger"] = verify_package(tam, pub)["ok"]
shutil.copytree(pkg, tam, dirs_exist_ok=True)
mj = json.loads((tam / "manifest.json").read_text())
mj["model"]["license"] = "MIT"
(tam / "manifest.json").write_text(json.dumps(mj))
R["tamper_manifest_license"] = verify_package(tam, pub)["ok"]
other_pub = generate_key(work / "other.key")
R["wrong_trusted_key"] = verify_package(pkg, other_pub)["ok"]

# 6. lineage: fine-tune vs unrelated -----------------------------------------
log("lineage")
for nm in ("SmolLM2-135M-Instruct", "SmolLM-135M"):
    v = ops.verify(models / nm, pkg, pub)
    R[f"lineage_{nm}"] = {k: v[k] for k in ("verdict", "exact_slots", "matched_slots", "mismatched_slots",
                                             "match_share_core", "sketch_cosine_median")}
d = ops.diff(base, models / "SmolLM2-135M-Instruct", top=3)
R["diff_instruct"] = {k: d[k] for k in ("verdict", "finding", "relative_change_total")}

# 7. frankenmerge via mergekit config -----------------------------------------
log("mergekit")
inst = Checkpoint(models / "SmolLM2-135M-Instruct")
merged = {}
for n_ in base.names():
    lay = int(n_.split(".")[2]) if n_.startswith("model.layers.") else None
    src = inst if (lay is not None and lay >= 15) else base
    merged[n_] = np.array(src.raw(n_))
mdir = work / "frankenmerge"
DictCheckpoint(merged, dict(base.config)).save(mdir)
cfg = {"merge_method": "passthrough", "dtype": "bfloat16",
       "slices": [{"sources": [{"model": "HuggingFaceTB/SmolLM2-135M", "layer_range": [0, 15]}]},
                  {"sources": [{"model": "HuggingFaceTB/SmolLM2-135M-Instruct", "layer_range": [15, 30]}]}]}
(work / "merge.yaml").write_text(yaml.safe_dump(cfg))
r = from_mergekit(work / "merge.yaml", work / "merge.aibom", mdir,
                  {"HuggingFaceTB/SmolLM2-135M": str(base_dir),
                   "HuggingFaceTB/SmolLM2-135M-Instruct": str(models / "SmolLM2-135M-Instruct")},
                  {"HuggingFaceTB/SmolLM2-135M": "Apache-2.0", "HuggingFaceTB/SmolLM2-135M-Instruct": "Apache-2.0"},
                  key_path=key)
R["mergekit_passthrough"] = {"lineage_share": r["lineage_share"], "attribution": r["attribution"],
                             "by_origin": [(o["name"], o["slot_share"]) for o in lineage(work / "merge.aibom")["by_origin"]]}
slerp = {"merge_method": "slerp", "base_model": "A",
         "slices": [{"sources": [{"model": "A", "layer_range": [0, 30]}, {"model": "B", "layer_range": [0, 30]}]}],
         "parameters": {}}
slerp["slices"][0]["sources"][1]["parameters"] = {"t": [0, 0.5, 1]}
(work / "slerp.yaml").write_text(yaml.safe_dump(slerp))
r2 = from_mergekit(work / "slerp.yaml", work / "slerp.aibom", num_layers=30)
R["mergekit_slerp_layer_level"] = {"lineage_share": r2["lineage_share"], "ledger_level": r2["ledger_level"]}

# 8. CycloneDX validity -------------------------------------------------------
log("cyclonedx")
from cyclonedx.schema import SchemaVersion
from cyclonedx.validation.json import JsonStrictValidator
val = JsonStrictValidator(SchemaVersion.V1_6)
R["cyclonedx_valid"] = {}
for name in ("smollm2.aibom", "merge.aibom", "slerp.aibom"):
    bom = cyclonedx(work / name)
    (work / f"{name}.cdx.json").write_text(json.dumps(bom, indent=2))
    err = val.validate_str(json.dumps(bom))
    R["cyclonedx_valid"][name] = err is None if err is None else str(err)[:300]

print(json.dumps(R, indent=1, default=str))
