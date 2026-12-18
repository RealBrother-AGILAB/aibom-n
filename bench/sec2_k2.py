"""SEC2 K-2: invariant fingerprint on Qwen2.5-1.5B-Instruct attack copies and the 12 PolyPythias negative pairs.
usage: python bench/sec2_k2.py SEC2_DIR WORK OUT.json"""
import json, shutil, subprocess, sys, time
from pathlib import Path
from aibom_n.formats import open_model
from aibom_n.invariant import distance, invariant_fingerprint
S, W, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
W.mkdir(parents=True, exist_ok=True)
TAU = 0.0018
res = json.loads(out.read_text()) if out.exists() else {"tau": TAU, "positive": {}, "records": {}, "negative": {}}
def save(): out.write_text(json.dumps(res, indent=1))
def fp(p):
    t = time.time(); f = invariant_fingerprint(open_model(p)); return f, round(time.time() - t, 1)
master = S / "m/qwen15i"
fm, tm = fp(master)
res["master_fp_seconds"] = tm
for label, kind, seed, dt, gate in [("A2 rotation (BF16)", "rot", 7, "bf16", True), ("A3 permutation (BF16)", "perm", 8, "bf16", True),
                                    ("A2+A3 (BF16)", "rotperm", 9, "bf16", False), ("A2 rotation (float32)", "rot", 7, "f32", False)]:
    key = "positive" if gate else "records"
    if label in res[key]:
        continue
    d = W / f"q_{kind}_{dt}"
    args = [sys.executable, "bench/sec2_attacks.py", str(master), str(d), kind, str(seed)] + (["f32"] if dt == "f32" else [])
    subprocess.run(args, check=True, capture_output=True)
    f, t = fp(d)
    r = distance(fm, f, detail=True)
    fc = subprocess.run([sys.executable, "bench/sec2_funcheck.py", str(master), str(d), "64", "bf16"], capture_output=True, text=True)
    func = json.loads(fc.stdout.strip().splitlines()[-1]) if fc.returncode == 0 else {"error": fc.stderr[-300:]}
    res[key][label] = {"distance": r["distance"], "compared": r["compared"], "skipped": r["skipped"],
                       "max_matrix": max(r["per_matrix"].values()), "same": r["distance"] <= TAU,
                       "funcheck_bf16_compute": func, "fp_seconds": t}
    print(label, r["distance"], func, flush=True)
    shutil.rmtree(d)
    save()
cache = {}
def fpc(p):
    if p not in cache: cache[p] = fp(p)[0]
    return cache[p]
for s, n in (("160m", 9), ("410m", 3)):
    for i in range(1, n + 1):
        lab = f"pythia-{s} s0~seed{i}"
        if lab in res["negative"]:
            continue
        r = distance(fpc(S / f"m/p{s}-s0"), fpc(S / f"m/p{s}-s{i}"), detail=True)
        res["negative"][lab] = {"distance": r["distance"], "compared": r["compared"], "skipped": r["skipped"],
                                "min_matrix": min(r["per_matrix"].values()), "different": r["distance"] > TAU}
        print(lab, r["distance"], flush=True)
        save()
inst = Path("/home/claude/models/SmolLM2-135M-Instruct")
if inst.exists():
    r = distance(fpc(S / "m/smol"), fpc(inst), detail=True)
    res["records"]["SmolLM2-135M ~ SmolLM2-135M-Instruct"] = {"distance": r["distance"], "same": r["distance"] <= TAU,
                                                              "min_matrix": min(r["per_matrix"].values())}
pos_ok = all(v["same"] for v in res["positive"].values())
neg_ok = all(v["different"] for v in res["negative"].values()) and len(res["negative"]) == 12
res["K-2"] = pos_ok and neg_ok
negs = sorted(v["distance"] for v in res["negative"].values())
res["negative_distribution"] = {"min": negs[0], "median": negs[len(negs) // 2], "max": negs[-1]}
save(); print("K-2", res["K-2"], res["negative_distribution"])
