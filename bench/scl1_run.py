"""SCL1 (pre-registration sha256 ef6384dd...): invariant fingerprint v2 on Qwen2.5-1.5B-Instruct rescaled copies,
the SEC2 rotation / permutation copies, and the 12 PolyPythias negative pairs.
usage: python bench/scl1_run.py SEC2_DIR WORK OUT.json {neg,qwen,summary}"""
import json, shutil, subprocess, sys, time
from pathlib import Path
from aibom_n.formats import open_model
from aibom_n.invariant import distance, invariant_fingerprint, invariant_fingerprint_v2
S, W, out, phase = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
W.mkdir(parents=True, exist_ok=True)
TAU2 = 0.0031
res = json.loads(out.read_text()) if out.exists() else {"tau2": TAU2, "copies": {}, "negative": {}, "records": {}}
save = lambda: out.write_text(json.dumps(res, indent=1))


def fp2(p):
    t = time.time()
    return invariant_fingerprint_v2(open_model(p)), round(time.time() - t, 1)


if phase == "neg":
    cache = {}
    for s, n in (("160m", 9), ("410m", 3)):
        for i in range(1, n + 1):
            lab = f"pythia-{s} s0~seed{i}"
            if lab in res["negative"]:
                continue
            for k in (f"p{s}-s0", f"p{s}-s{i}"):
                if k not in cache:
                    cache[k] = fp2(S / "m" / k)[0]
            d = distance(cache[f"p{s}-s0"], cache[f"p{s}-s{i}"])
            res["negative"][lab] = {"distance": d, "different": d > TAU2}
            print(lab, d, flush=True)
            save()
    inst = Path("/home/claude/models/SmolLM2-135M-Instruct")
    res["records"]["SmolLM2-135M ~ SmolLM2-135M-Instruct (v2)"] = distance(fp2(S / "m/smol")[0], fp2(inst)[0])
    save()

if phase == "qwen":
    master = S / "m/qwen15i"
    fm, tm = fp2(master)
    fm1 = invariant_fingerprint(open_model(master))
    res["records"]["v2_seconds_qwen1.5b"] = tm
    for label, kind, seed in (("A5 rescaling", "scale", 31), ("A2+A3+A5", "rotpermscale", 32),
                              ("A2 rotation", "rot", 7), ("A3 permutation", "perm", 8)):
        if label in res["copies"]:
            continue
        d = W / f"q_{kind}"
        subprocess.run([sys.executable, "bench/sec2_attacks.py", str(master), str(d), kind, str(seed)], check=True,
                       capture_output=True)
        f2, t = fp2(d)
        rec = {"v2_distance": distance(fm, f2), "v1_distance": distance(fm1, invariant_fingerprint(open_model(d)))}
        rec["same_v2"] = rec["v2_distance"] <= TAU2
        if kind == "scale":
            fc = subprocess.run([sys.executable, "bench/sec2_funcheck.py", str(master), str(d), "64", "bf16"],
                                capture_output=True, text=True)
            rec["funcheck_bf16_compute"] = json.loads(fc.stdout.strip().splitlines()[-1]) if fc.returncode == 0 else fc.stderr[-300:]
        res["copies"][label] = rec
        print(label, rec, flush=True)
        shutil.rmtree(d)
        save()

if phase == "summary":
    c = res["copies"]
    res["S-1"] = c["A5 rescaling"]["same_v2"] and c["A2+A3+A5"]["same_v2"]
    res["S-2"] = c["A2 rotation"]["same_v2"] and c["A3 permutation"]["same_v2"]
    res["S-3"] = len(res["negative"]) == 12 and all(v["different"] for v in res["negative"].values())
    negs = sorted(v["distance"] for v in res["negative"].values())
    res["negative_distribution"] = {"min": negs[0], "median": negs[len(negs) // 2], "max": negs[-1]}
    save()
    print({k: res[k] for k in ("S-1", "S-2", "S-3")}, res["negative_distribution"])
