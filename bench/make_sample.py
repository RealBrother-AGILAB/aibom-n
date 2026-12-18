"""Build an AIBOM-N ledger sample bundle for one model: signed package (+ keyed commitment, transparency proof,
optional skill cards), CycloneDX export, verify / log-verify / verify-keyed reports, a one-bit (or one-nibble) tamper
demo, and readable dumps. Every heavy step runs as its own process, one at a time.
Sample keys are made in a temporary folder and deleted at the end.

usage: python bench/make_sample.py SPEC.json
SPEC: {"model": dir, "name": str, "license": str, "out": dir, "skills_map": dir|null,
       "tamper": {"tensor": name, "byte": offset_in_tensor, "mask": int, "expect": slot, "note": str},
       "csv": "full" | "sampled", "bundle_keyed": bool}
"""
import csv, json, os, random, shutil, subprocess, sys, tempfile, time
from pathlib import Path

spec = json.loads(Path(sys.argv[1]).read_text())
model, out = Path(spec["model"]), Path(spec["out"])
shutil.rmtree(out, ignore_errors=True)
(out / "reports").mkdir(parents=True)
(out / "readable").mkdir()
PY = [sys.executable, "-m", "aibom_n.cli"]
pkg = out / (Path(spec["out"]).name.split("_")[-1] + ".aibom") if spec.get("pkg_name") is None else out / spec["pkg_name"]
times = {}


def run(args, report=None, check=True):
    t = time.time()
    r = subprocess.run(PY + [str(a) for a in args], capture_output=True, text=True)
    times[report or args[0]] = round(time.time() - t, 1)
    txt = (r.stdout + (r.stderr if r.returncode else "")).strip()
    lines = [ln for ln in txt.splitlines() if "Warning" not in ln and "warn(" not in ln]
    if report:
        (out / "reports" / report).write_text("\n".join(lines) + "\n")
    if check and r.returncode not in (0, 1):
        raise SystemExit(f"{args[0]} failed:\n{txt[-1500:]}")
    print(args[0], times[report or args[0]], "s", flush=True)
    return "\n".join(lines)


tmp = Path(tempfile.mkdtemp(prefix="sample_keys_"))
try:
    issuer_pub = run(["keygen", tmp / "issuer.pem"]).split()[-1]
    log_pub = run(["keygen", tmp / "log.pem"]).split()[-1]
    run(["keygen-keyed", tmp / "keyed.secret"])
    run(["mint", model, "--out", pkg, "--name", spec["name"], "--license", spec["license"], "--key", tmp / "issuer.pem",
         "--keyed-key", tmp / "keyed.secret", "--keyed-out", out / "issuer_only_keyed"], "mint.txt")
    if spec.get("skills_map"):
        run(["skills-import", spec["skills_map"], pkg, "--model", model, "--key", tmp / "issuer.pem"], "skills_import.txt")
    run(["log-append", pkg, "--log", out / "sample_log", "--log-key", tmp / "log.pem"], "log_append.txt")
finally:
    shutil.rmtree(tmp)                                   # sample keys never outlive the build

run(["export", pkg, "-o", out / "reports" / "cyclonedx.json"], "export.txt")
run(["inspect", pkg], "inspect.txt")
run(["verify", model, pkg], "verify_original.txt")
run(["log-verify", pkg, "--log-pubkey", log_pub, "--log", out / "sample_log"], "log_verify.txt")
run(["verify-keyed", model, pkg, "--keyed-dir", out / "issuer_only_keyed"], "verify_keyed_original.txt")
if spec.get("skills_map"):
    run(["skills", pkg], "skills.txt")

# tamper demo: copy only the shard holding the tensor, hard-link the rest, flip bits, verify
tp = spec["tamper"]
tdir = out.parent / (out.name + "_tampered_tmp")
shutil.rmtree(tdir, ignore_errors=True)
tdir.mkdir()
idx = model / "model.safetensors.index.json"
shard = json.loads(idx.read_text())["weight_map"][tp["tensor"]] if idx.exists() else "model.safetensors"
for f in model.iterdir():
    if f.is_file():
        (shutil.copy2 if f.name == shard else os.link)(f, tdir / f.name)
import struct
with open(tdir / shard, "r+b") as fh:
    hl = struct.unpack("<Q", fh.read(8))[0]
    hdr = json.loads(fh.read(hl))
    off = 8 + hl + hdr[tp["tensor"]]["data_offsets"][0] + tp["byte"]
    fh.seek(off)
    x = fh.read(1)[0]
    fh.seek(off)
    fh.write(bytes([x ^ tp["mask"]]))
fd = os.open(tdir / shard, os.O_RDONLY)
os.fsync(fd)
os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
os.close(fd)
v = run(["verify", tdir, pkg], "verify_tampered.txt")
shutil.rmtree(tdir)
tamper_ok = f"not bit-exact: {tp['expect']}" in v

# readable dumps
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from aibom_n.ledger import Ledger
from aibom_n.slots import SlotId
led = Ledger.read(pkg / "ledger.parquet")
man = json.loads((pkg / "manifest.json").read_text())
tnames = {int(k): v for k, v in (man.get("tensor_slots") or {}).items()}
ann = {}
if (pkg / "annotations" / "gm_annotations.parquet").exists():
    import pyarrow.parquet as pq
    ann = {r["slot_uid"]: r for r in pq.read_table(pkg / "annotations" / "gm_annotations.parquet",
                                                    columns=["slot_uid", "gm_expr_usage_mean", "gm_func_pools"]).to_pylist()}
n = len(led.slot_uid)
uids = led.slot_uid.astype(np.uint64)
units = (uids >> np.uint64(60)).astype(int)
if spec["csv"] == "full":
    sel = np.arange(n)
else:
    non_ffn = np.flatnonzero(units != 1)
    ffn = np.flatnonzero(units == 1)
    first = ffn[:2880]
    target = [i for i in ffn if str(SlotId.from_uid(int(uids[i]))) == tp["expect"]]
    rnd = np.array(sorted(random.Random(20261216).sample(list(ffn), 5000)))
    sel = np.unique(np.concatenate([non_ffn, first, np.array(target, dtype=int), rnd]))


def status(f):
    return "|".join(k for k, b in (("ACTIVE", 1), ("TRANSPLANTED", 2), ("REVOKED", 4), ("GRAFTED", 8)) if f & b) or "0"


rows = []
for i in sel:
    u = int(uids[i])
    s = SlotId.from_uid(u)
    a = ann.get(u)
    rows.append({"slot": str(s), "slot_uid_hex": f"{u:016x}", "unit": s.unit_type.short, "layer": s.layer_id,
                 "block": s.block_id, "index": s.unit_idx, "status": status(int(led.status_flag[i])),
                 "origin_ref": int(led.origin_ref[i]), "weight_fp_b3": led.weight_fp_b3[i].hex(),
                 "norm": f"{float(led.norm_f16[i]):.5g}", "sketch_int8x32": " ".join(map(str, led.sketch[i].tolist())),
                 "tensor_name": tnames.get(u, ""), "gm_usage_mean": f"{a['gm_expr_usage_mean']:.4g}" if a else "",
                 "gm_pools": (a or {}).get("gm_func_pools") or ""})
name = "ledger_full.csv" if spec["csv"] == "full" else "ledger_sampled.csv"
with open(out / "readable" / name, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
(out / "readable" / "manifest_pretty.json").write_text(json.dumps(man, ensure_ascii=False, indent=2))
(out / "readable" / "components_pretty.json").write_text(json.dumps(json.loads((pkg / "components.json").read_text()),
                                                                    ensure_ascii=False, indent=2))
sizes = {}
for root, _, fs in os.walk(pkg):
    for f in fs:
        p = os.path.join(root, f)
        sizes[os.path.relpath(p, pkg)] = os.path.getsize(p)
summary = {"issuer_pubkey": issuer_pub, "log_pubkey": log_pub, "slots": man["slots"], "model": man["model"],
           "times_s": times, "tamper": {**tp, "pinned_exactly": tamper_ok}, "csv": name, "csv_rows": len(rows),
           "ledger_rows": n, "sizes": sizes, "keyed": man.get("keyed_sketch", {}).get("n"),
           "components": {k: v["files"] for k, v in json.loads((pkg / "components.json").read_text())["components"].items()},
           "example_rows": [r for r in rows if r["unit"] != "ffn"][:0]}
pick = []
for unit, k in (("ffn", 2), ("head", 2), ("kv", 1), ("router", 2), ("tensor", 2), ("comp", 10)):
    pick += [r for r in rows if r["unit"] == unit][:k]
pick += [r for r in rows if r["slot"] == tp["expect"]]
summary["example_rows"] = pick
(out / "sample_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
if not spec.get("bundle_keyed", True):
    keep = out.parent / (out.name + "_issuer_only_keyed")
    shutil.rmtree(keep, ignore_errors=True)
    shutil.move(str(out / "issuer_only_keyed"), keep)
print(json.dumps({k: summary[k] for k in ("slots", "times_s", "tamper", "csv_rows")}, ensure_ascii=False))
