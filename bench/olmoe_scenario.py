"""OLMoE-1B-7B (16 layers x 64 experts): mint, INT4 verify, expert swap."""
import json, sys, time, resource
from pathlib import Path
from aibom_n import ops
from aibom_n.arch import plan
from aibom_n.manifest import generate_key
from aibom_n.quantsim import LazyView
from aibom_n.tensors import Checkpoint

model, work = Path(sys.argv[1]), Path(sys.argv[2]); work.mkdir(parents=True, exist_ok=True)
log = lambda *a: print(*a, file=sys.stderr, flush=True)
key = work / "k.pem"; pub = generate_key(key); R = {}
ck = Checkpoint(model); p = plan(ck)
R["plan"] = {"architecture": p.architecture, "counts": p.counts(), "total": sum(g.count for g in p.groups),
             "weights_gb": round(sum(f.stat().st_size for f in model.glob("*.safetensors")) / 1e9, 2)}
log(R["plan"])
for name, sk in (("mint_sketch", True), ("mint_nosketch", False)):
    t = time.time(); r = ops.mint(model, work / f"{name}.aibom", "OLMoE-1B-7B-0924", "Apache-2.0", key, with_sketch=sk)
    R[name] = {k: r[k] for k in ("slots", "ledger_bytes_per_slot", "ledger_vs_weights_pct", "seconds")}
    R[name]["ledger_mb"] = round((work / f"{name}.aibom" / "ledger.parquet").stat().st_size / 1e6, 2); log(name, R[name])
pkg = work / "mint_sketch.aibom"
t = time.time(); v = ops.verify(ck, pkg, pub)
R["verify_master"] = {"verdict": v["verdict"], "seconds": round(time.time() - t, 1)}; log(R["verify_master"])
for scheme in ("int4_g128", "fp8_e4m3"):
    t = time.time(); v = ops.verify(LazyView(ck, scheme), pkg, pub)
    R[f"verify_{scheme}"] = {k: v[k] for k in ("verdict", "matched_slots", "uncertain_slots", "mismatched_slots",
                                                "sketch_cosine_min", "sketch_cosine_median")}
    R[f"verify_{scheme}"]["seconds"] = round(time.time() - t, 1); log(scheme, R[f"verify_{scheme}"])
# unauthorized expert swap: layer 15 expert 42 replaced by expert 7, served in INT4
ov = {}
for part in ("gate_proj", "up_proj", "down_proj"):
    ov[f"model.layers.15.mlp.experts.42.{part}.weight"] = ck.f32(f"model.layers.15.mlp.experts.7.{part}.weight")
t = time.time(); v = ops.verify(LazyView(ck, "int4_g128", ov), pkg, pub, list_max=5000)
bad = [f for f in v["flagged"] if f["state"] == "mismatch"]
R["expert_swap_int4"] = {"verdict": v["verdict"], "mismatched_slots": v["mismatched_slots"],
                         "uncertain_slots": v["uncertain_slots"], "mismatch_by_layer": v["mismatch_by_layer"],
                         "all_in_L15_B42": all(f["slot"].startswith("ffn/L15/B42/") for f in bad),
                         "seconds": round(time.time() - t, 1)}
log(R["expert_swap_int4"])
R["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)
print(json.dumps(R, indent=1))
