"""SEC2 K-3: transparency log. Genuine packages pass; A4a (re-signed, genuine proof kept) and A4b (re-signed, proof
from the attacker's own log) are rejected; A4c (re-signed and entered in the real log) recorded.
usage: python bench/sec2_k3.py PKG [PKG ...] --out OUT.json   (packages must be signed)"""
import json, shutil, sys, tempfile
from pathlib import Path
from aibom_n import translog
from aibom_n.manifest import generate_key, load_key, read_manifest, verify_package, write_manifest
args = sys.argv[1:]
out = Path(args[args.index("--out") + 1]); pkgs = [Path(x) for x in args[:args.index("--out")]]
tmp = Path(tempfile.mkdtemp(prefix="sec2k3_"))
res = {"genuine": {}, "A4a": {}, "A4b": {}, "A4c": {}}
try:
    log_pub = generate_key(tmp / "log.pem"); generate_key(tmp / "attacker.pem"); generate_key(tmp / "fakelog.pem")
    log = tmp / "log"
    work = []
    for p in pkgs:
        c = tmp / ("g_" + p.parent.name + "_" + p.name)
        shutil.copytree(p, c)
        (c / "transparency.json").unlink(missing_ok=True)
        work.append(c)
    # filler issuances so proofs have depth
    for i in range(29):
        f = tmp / f"filler{i}"; f.mkdir(); (f / "ledger.parquet").write_bytes(bytes([i]))
        k = tmp / f"fk{i}.pem"; generate_key(k)
        write_manifest(f, {"model": {"name": f"filler{i}", "origin_hash": f"{i:02x}" * 32}}, load_key(k))
        translog.append(log, f, tmp / "log.pem")
        if i == 13:
            for c in work:
                translog.append(log, c, tmp / "log.pem")
    for c in work:
        name = read_manifest(c)["model"]["name"]
        r = translog.verify(c, log_pub, log)
        res["genuine"][name] = {"ok": r["ok"], "errors": r["errors"], "index": r.get("index"), "tree_size": r.get("tree_size"),
                                "package_ok": verify_package(c)["ok"], "issuer_conflict": r.get("issuer_conflict")}
        a = tmp / ("a4a_" + c.name); shutil.copytree(c, a)
        write_manifest(a, read_manifest(a), load_key(tmp / "attacker.pem"))
        r = translog.verify(a, log_pub, log)
        res["A4a"][name] = {"rejected": not r["ok"], "errors": r["errors"], "package_signature_ok": verify_package(a)["ok"]}
        b = tmp / ("a4b_" + c.name); shutil.copytree(a, b)
        translog.append(tmp / "fakelog", b, tmp / "fakelog.pem")
        r = translog.verify(b, log_pub)
        res["A4b"][name] = {"rejected": not r["ok"], "errors": r["errors"]}
        d = tmp / ("a4c_" + c.name); shutil.copytree(a, d)
        translog.append(log, d, tmp / "log.pem")
        r = translog.verify(d, log_pub, log)
        res["A4c"][name] = {"proof_ok": r["ok"], "issuer_conflict": r.get("issuer_conflict"),
                            "is_first_issuer": r.get("is_first_issuer"), "issuers": len(r.get("issuers_of_origin", []))}
        g = translog.verify(c, log_pub, log)          # the genuine package after the attacker's entry
        res["A4c"][name]["genuine_still_first_issuer"] = g.get("is_first_issuer")
    res["log_size"] = len((log / "entries.jsonl").read_text().splitlines())
finally:
    shutil.rmtree(tmp)
res["K-3"] = (all(v["ok"] for v in res["genuine"].values()) and all(v["rejected"] for v in res["A4a"].values())
              and all(v["rejected"] for v in res["A4b"].values()))
out.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1)[:1500]); print("K-3", res["K-3"])
