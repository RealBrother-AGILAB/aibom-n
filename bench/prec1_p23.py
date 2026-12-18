"""PREC1 P-2 / P-3: master package of Qwen3-0.6B, then verify the five 0.6B releases against it.
P-2: verdict requantized, mismatched 0, sketch cosine min >= 0.80.  P-3: structure_changed 0, missing 0.
usage: python bench/prec1_p23.py MODELS_DIR WORK_DIR OUT.json"""
import json, sys, time
from pathlib import Path

from aibom_n import ops

M, W, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
W.mkdir(parents=True, exist_ok=True)
pkg = W / "qwen3-0.6b.aibom"
t0 = time.time()
if not pkg.exists():
    ops.mint(M / "q06", out=pkg, name="Qwen/Qwen3-0.6B@c1899de289", license="apache-2.0")
mint_s = round(time.time() - t0, 1)
res = {"master": {"package": str(pkg.name), "mint_seconds": mint_s}, "pairs": {}}
for label, d in [("FP8 native", "fp8"), ("FP8 CT channel", "ctch"), ("FP8 CT block", "ctblk"),
                 ("NVFP4 ModelOpt", "nvmo"), ("NVFP4 CT", "nvct")]:
    t0 = time.time()
    r = ops.verify(M / d, pkg)
    keep = {k: r.get(k) for k in ("verdict", "compared_slots", "matched_slots", "uncertain_slots", "mismatched_slots",
                                  "low_energy_slots", "missing_slots", "extra_slots", "tied_head_absent",
                                  "derived_buffers_absent", "exact_slots", "match_share_core", "sketch_cosine_min",
                                  "sketch_cosine_median", "candidate_dtypes")}
    keep["seconds"] = round(time.time() - t0, 1)
    keep["components_verdict"] = (r.get("components") or {}).get("verdict")
    keep["components_warnings"] = (r.get("components") or {}).get("warnings")
    keep["P-2"] = (r.get("verdict") == "requantized" and r.get("mismatched_slots") == 0
                   and (r.get("sketch_cosine_min") or 0) >= 0.80)
    keep["P-3"] = r.get("verdict") != "structure_changed" and r.get("missing_slots") == 0
    res["pairs"][label] = keep
    print(label, keep["verdict"], keep["mismatched_slots"], keep["sketch_cosine_min"], keep["missing_slots"],
          keep["P-2"], keep["P-3"], flush=True)
res["P-2"] = all(v["P-2"] for v in res["pairs"].values())
res["P-3"] = all(v["P-3"] for v in res["pairs"].values())
out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
print("P-2", res["P-2"], "P-3", res["P-3"])
