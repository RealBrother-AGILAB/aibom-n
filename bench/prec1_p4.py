"""PREC1 P-4: mint nvidia/Qwen3-8B-FP4 (NVFP4 ModelOpt) in a child process and read its peak RSS.
Gate: peak <= 6 GB. usage: python bench/prec1_p4.py MODEL_DIR WORK_DIR OUT.json"""
import json, resource, subprocess, sys, time
from pathlib import Path

model, W, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
W.mkdir(parents=True, exist_ok=True)
child = ("import sys, json; from aibom_n import ops; from aibom_n.formats import open_model\n"
         "ck = open_model(sys.argv[1]); print(json.dumps({'reader': type(ck).__name__, 'tensors': len(ck.names()),"
         " 'derived': len(ck.derived()) if hasattr(ck, 'derived') else 0}), flush=True)\n"
         "ops.mint(sys.argv[1], out=sys.argv[2], name='nvidia/Qwen3-8B-FP4@ccd10a893c', license='other')\n")
t0 = time.time()
p = subprocess.run([sys.executable, "-c", child, str(model), str(W / "qwen3-8b-fp4.aibom")], capture_output=True, text=True)
secs = round(time.time() - t0, 1)
peak_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
info = json.loads(p.stdout.strip().splitlines()[0]) if p.returncode == 0 else None
res = {"returncode": p.returncode, "seconds": secs, "peak_rss_gb": round(peak_kb / 1024 / 1024, 3), "reader": info,
       "stderr_tail": p.stderr[-800:] if p.returncode else None}
if p.returncode == 0:
    man = json.loads((W / "qwen3-8b-fp4.aibom" / "manifest.json").read_text())
    res["slots"] = man.get("slots")
    res["dtypes_core"] = man["model"].get("dtypes_core")
res["P-4"] = p.returncode == 0 and res["peak_rss_gb"] <= 6.0
out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
print(json.dumps(res, ensure_ascii=False))
