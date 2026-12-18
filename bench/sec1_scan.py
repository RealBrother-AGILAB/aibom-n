"""SEC1 record: real-world scan. 200 random Hub repos tagged base_model Qwen/Qwen2.5-1.5B-Instruct (seed 20261215),
component diff against the master. Pickle and other LFS files: SHA-256 from LFS metadata only (never downloaded).
GGUF-only repos: tokenizer / template read from the first GGUF file's metadata by byte range.
usage: python bench/sec1_scan.py MASTER_DIR OUT.json"""
import json, random, sys, time, traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from sec1_hub import api, gguf_head, hub_source

from aibom_n import components as C

master, out = Path(sys.argv[1]), Path(sys.argv[2])
MREPO, MREV = "Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
comp_m = C.collect_path(master)
mi = api.model_info(MREPO, revision=MREV, files_metadata=True)
known = {s.blob_id: (master / s.rfilename).read_bytes() for s in mi.siblings
         if (master / s.rfilename).exists() and not s.lfs and s.blob_id}
repos = sorted(m.id for m in api.list_models(filter=f"base_model:{MREPO}", limit=10000))
pool = [r for r in repos if r != MREPO]
sample = random.Random(20261215).sample(pool, 200)
res = json.loads(out.read_text()) if out.exists() else {"pool": len(pool), "seed": 20261215, "repos": {}}
for i, r in enumerate(sample):
    if r in res["repos"]:
        continue
    rec = {}
    try:
        src, info = hub_source(r, known=known)
        tags = [t for t in (info.tags or []) if t.startswith("base_model:")]
        rec["relation"] = sorted({t.split(":")[1] for t in tags if t.count(":") >= 2}) or ["unspecified"]
        rec["revision"] = info.sha
        comps = C.collect(src)
        ggufs = [s.rfilename for s in info.siblings if s.rfilename.endswith(".gguf")]
        rec["gguf_files"] = len(ggufs)
        if ggufs and "tokenizer_vocab" not in comps:
            f = sorted(ggufs, key=lambda x: (("q4_k_m" not in x.lower()), x))[0]
            try:
                comps.update(C.collect_gguf(C.gguf_metadata(gguf_head(r, f, info.sha, 8 << 20))))
            except Exception:
                comps.update(C.collect_gguf(C.gguf_metadata(gguf_head(r, f, info.sha, 40 << 20))))
            rec["gguf_read"] = f
        d = C.diff(comp_m, comps)
        rec.update({k: d[k] for k in ("changed", "added", "removed", "warnings", "detail")})
        rec["present"] = d["present"]
        rec["has"] = sorted({c["kind"] for c in comps.values()})
        if "chat_template" in comps:
            rec["template_same"] = comps["chat_template"]["hash"] == comp_m["chat_template"]["hash"]
        if "tokenizer_vocab" in comps:
            rec["vocab_same"] = comps["tokenizer_vocab"]["hash"] == comp_m["tokenizer_vocab"]["hash"]
    except Exception as e:
        rec = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    res["repos"][r] = rec
    if i % 10 == 0:
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
        print(i, r, rec.get("warnings", rec.get("error")), flush=True)
out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
print("DONE", len(res["repos"]))
