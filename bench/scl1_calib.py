"""SCL1 calibration (before the pre-registration is fixed): invariant fingerprint v2 on models outside the test set.
usage: python bench/scl1_calib.py SEC2_DIR SCL1_DIR OUT.json"""
import json, sys, time
from pathlib import Path
from aibom_n.formats import open_model
from aibom_n.invariant import distance, invariant_fingerprint, invariant_fingerprint_v2
S, C, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
cache = {}
def fp(p, v):
    if (p, v) not in cache:
        t = time.time(); cache[(p, v)] = (invariant_fingerprint_v2 if v == 2 else invariant_fingerprint)(open_model(p))
        print("fp", v, p.name, round(time.time() - t, 1), flush=True)
    return cache[(p, v)]
pos = [(S / "m/smol", C / f"calib/smol_{k}") for k in ("scale", "rotpermscale")] + [(S / "m/smol", S / f"calib/smol_{k}") for k in ("rot", "perm", "rotperm")]
neg = [(S / f"m/p{s}-s0", S / f"m/p{s}-s{i}") for s in ("70m", "14m") for i in (1, 2, 3)]
res = {"positive": {}, "negative": {}, "v1_on_scaled": {}}
for kind, pairs in (("positive", pos), ("negative", neg)):
    for a, b in pairs:
        d = distance(fp(a, 2), fp(b, 2), detail=True)
        res[kind][f"{a.name}~{b.name}"] = {"distance": d["distance"], "compared": d["compared"]}
        print(kind, b.name, d["distance"], flush=True)
for a, b in pos[:2]:
    res["v1_on_scaled"][b.name] = distance(fp(a, 1), fp(b, 1))
mp = max(v["distance"] for v in res["positive"].values()); mn = min(v["distance"] for v in res["negative"].values())
res.update(max_positive=mp, min_negative=mn, threshold_geometric_mid=(mp * mn) ** 0.5 if mp < mn else None)
out.write_text(json.dumps(res, indent=1)); print("max_pos", mp, "min_neg", mn, "tau", res["threshold_geometric_mid"], res["v1_on_scaled"])
