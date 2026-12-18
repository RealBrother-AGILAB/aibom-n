"""GOSS1 (pre-registration sha256 84f32c70...): gpt-oss-20b MXFP4 fused experts as per-expert FFN slots.
G-1 coverage, G-2 structure, G-3 mint -> verify exact, G-4 one flipped nibble names one neuron, G-5 mint peak memory.
usage: python bench/goss1_run.py MODEL_DIR WORK OUT.json"""
import json, os, resource, shutil, subprocess, sys, time
from collections import Counter
from pathlib import Path

import numpy as np

from aibom_n.arch import plan
from aibom_n.formats import open_model

model, W, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
W.mkdir(parents=True, exist_ok=True)
res = json.loads(out.read_text()) if out.exists() else {}
save = lambda: out.write_text(json.dumps(res, indent=1))

ck = open_model(model)
p = plan(ck)
if "G-1" not in res:
    total = sum(int(np.prod(ck.shape(n))) for n in ck.names())
    covered = 0
    seen = Counter()
    for g in p.groups:
        covered += g.count * sum(b - a for _, a, b in g.part_spans(ck))
        for part in g.parts:
            seen[part.name] += 1
    res["G-1"] = {"params": total, "covered": covered, "names": len(ck.names()), "names_in_slots": len(seen),
                  "names_twice": sum(1 for v in seen.values() if v > 1)}
    res["G-1"]["pass"] = total == covered and len(seen) == len(ck.names()) and res["G-1"]["names_twice"] == 0
    per = Counter()
    for g in p.groups:
        per[(g.layer, g.unit_type.short)] += g.count
    layers = sorted({g.layer for g in p.groups if g.unit_type.short == "ffn"})
    cfg = ck.config
    ok = all(per[(L, "ffn")] == 32 * 2880 and per[(L, "router")] == 32 and per[(L, "head")] == 64
             and per[(L, "kv")] == 8 for L in layers)
    sink_in_head = all(any(pt.name.endswith("self_attn.sinks") for pt in g.parts) for g in p.groups if g.unit_type.short == "head")
    res["G-2"] = {"architecture": p.architecture, "counts": p.counts(), "layers": len(layers),
                  "sinks_in_head_slots": sink_in_head, "pass": ok and p.architecture == "moe" and sink_in_head
                  and len(layers) == cfg.get("num_hidden_layers")}
    save()
    print("G-1", res["G-1"], "G-2", res["G-2"], flush=True)


del ck, p                     # the 2.2M-slot plan held here would sit beside each child process: free it first
import gc
gc.collect()


def child(code, *args):
    t = time.time()
    r = subprocess.run([sys.executable, "-c", code, *map(str, args)], capture_output=True, text=True)
    return r, round(time.time() - t, 1)


pkg = W / "gptoss20b.aibom"
if "G-5" not in res:
    shutil.rmtree(pkg, ignore_errors=True)
    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    r, secs = child("import sys, json; from aibom_n import ops; "
                    "print(json.dumps(ops.mint(sys.argv[1], out=sys.argv[2], name='openai/gpt-oss-20b@6cee5e81ee', license='apache-2.0')))",
                    model, pkg)
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1048576
    if r.returncode:
        res["G-5"] = {"pass": False, "returncode": r.returncode, "stderr": r.stderr[-600:], "peak_gb": round(peak, 3)}
        save()
        sys.exit(1)
    m = json.loads(r.stdout.strip().splitlines()[-1])
    res["mint"] = {"seconds": secs, "slots": m["slots"], "counts": m["counts"],
                   "ledger_bytes": (pkg / "ledger.parquet").stat().st_size, "ledger_vs_weights_pct": m["ledger_vs_weights_pct"]}
    res["G-5"] = {"peak_gb": round(peak, 3), "pass": peak <= 6.0}
    save()
    print("mint", res["mint"], res["G-5"], flush=True)

VER = ("import sys, json; from aibom_n import ops; v = ops.verify(sys.argv[1], sys.argv[2]); "
       "print(json.dumps({k: v.get(k) for k in ('verdict','compared_slots','exact_slots','missing_slots','extra_slots',"
       "'mismatched_slots','non_exact','candidate_dtypes')}))")
if "G-3" not in res:
    r, secs = child(VER, model, pkg)
    v = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else {"error": r.stderr[-600:]}
    res["G-3"] = {**v, "seconds": secs, "pass": v.get("verdict") == "exact" and v.get("exact_slots") == v.get("compared_slots")}
    save()
    print("G-3", res["G-3"], flush=True)

if "G-4" not in res:
    idx = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    tname = "model.layers.5.mlp.experts.gate_up_proj_blocks"
    shard = idx[tname]
    t2 = W / "tampered"
    shutil.rmtree(t2, ignore_errors=True)
    t2.mkdir()
    for f in model.iterdir():
        if f.is_file():
            if f.name == shard:
                shutil.copy2(f, t2 / f.name)
            else:
                os.link(f, t2 / f.name)
    import struct
    with open(t2 / shard, "r+b") as fh:
        hl = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hl))
        t = hdr[tname]
        E, R, G, B = t["shape"]
        e, row, g, b = 17, 1001, 40, 9                         # expert 17, fused column 1001 -> neuron 500 (up half)
        off = 8 + hl + t["data_offsets"][0] + ((e * R + row) * G + g) * B + b
        fh.seek(off)
        x = fh.read(1)[0]
        fh.seek(off)
        fh.write(bytes([x ^ 0x10]))
    # flush the copied shard and drop it from the page cache so the verify child does not share memory with it
    fd = os.open(t2 / shard, os.O_RDONLY)
    os.fsync(fd)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)
    os.sync()
    r, secs = child(VER, t2, pkg)
    v = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else {"error": r.stderr[-600:]}
    res["G-4"] = {"changed": {"tensor": tname, "expert": e, "block_row": row, "group": g, "byte": b, "bit": "0x10 (high nibble)"},
                  "expected": ["ffn/L5/B17/U500"], **v, "seconds": secs}
    res["G-4"]["pass"] = v.get("non_exact") == ["ffn/L5/B17/U500"]
    shutil.rmtree(t2)
    save()
    print("G-4", res["G-4"], flush=True)

if "records_norms" not in res:
    from aibom_n.ledger import Ledger
    led = Ledger.read(pkg / "ledger.parquet")
    u = led.slot_uid.astype(np.uint64)
    ffn = (u >> np.uint64(60)) == 1
    keys = (u[ffn] >> np.uint64(32)).astype(np.int64)
    nm = led.norm_f16[ffn].astype(np.float64)
    low, tot = 0, 0
    per_expert_dead = []
    for k in np.unique(keys):
        s = nm[keys == k]
        med = np.median(s)
        d = int((s < 0.1 * med).sum())
        low += d
        tot += len(s)
        per_expert_dead.append(d / len(s))
    res["records_norms"] = {"ffn_slots": tot, "below_10pct_of_expert_median": low, "share": low / tot,
                            "per_expert_share_max": max(per_expert_dead), "per_expert_share_median": float(np.median(per_expert_dead))}
    save()
res["pass_all"] = all(res[k]["pass"] for k in ("G-1", "G-2", "G-3", "G-4", "G-5"))
save()
print("GOSS1", {k: res[k]["pass"] for k in ("G-1", "G-2", "G-3", "G-4", "G-5")})
