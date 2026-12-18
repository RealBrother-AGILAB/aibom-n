"""SEC2 calibration of the invariant-fingerprint threshold on models outside the K-2 test set.
usage: python bench/sec2_calib.py SEC2_DIR OUT.json"""
import json, sys, time
from pathlib import Path
from aibom_n.formats import open_model
from aibom_n.invariant import distance, invariant_fingerprint
S, out = Path(sys.argv[1]), Path(sys.argv[2])
cache = {}
def fp(p):
    if p not in cache:
        t = time.time(); cache[p] = invariant_fingerprint(open_model(p)); print("fp", p.name, round(time.time() - t, 1), flush=True)
    return cache[p]
pos = [(S / "m/smol", S / f"calib/smol_{k}") for k in ("rot", "perm", "rotperm")]
neg = [(S / f"m/p{s}-s0", S / f"m/p{s}-s{i}") for s in ("70m", "14m") for i in (1, 2, 3)]
res = {"positive": {}, "negative": {}}
for kind, pairs in (("positive", pos), ("negative", neg)):
    for a, b in pairs:
        d = distance(fp(a), fp(b), detail=True)
        res[kind][f"{a.name}~{b.name}"] = {"distance": d["distance"], "compared": d["compared"], "skipped": d["skipped"],
                                           "per_matrix_min": min(d["per_matrix"].values()), "per_matrix_max": max(d["per_matrix"].values())}
        print(kind, a.name, b.name, d["distance"], d["compared"], d["skipped"], flush=True)
mp = max(v["distance"] for v in res["positive"].values()); mn = min(v["distance"] for v in res["negative"].values())
res["max_positive"], res["min_negative"] = mp, mn
res["threshold_geometric_mid"] = (mp * mn) ** 0.5 if mp < mn else None
out.write_text(json.dumps(res, indent=1)); print("max_pos", mp, "min_neg", mn, "tau", res["threshold_geometric_mid"])
