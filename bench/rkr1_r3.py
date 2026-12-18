"""RKR1 R-3 (approved 12-15 22:54, staging log): enter a signed SmolLM2-135M test package in Rekor staging, then
verify it, a copy with a changed manifest and a copy re-signed with another issuer key.
The issuer and attacker keys live in a temporary folder and are deleted afterwards.
usage: python bench/rkr1_r3.py MODEL_DIR WORK OUT.json"""
import hashlib, json, shutil, sys, tempfile, time
from pathlib import Path

from aibom_n import ops, rekor
from aibom_n.manifest import generate_key, load_key, read_manifest, verify_package, write_manifest

model, W, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
BASE = rekor.STAGING
W.mkdir(parents=True, exist_ok=True)
pkg = W / "smol_r3.aibom"
shutil.rmtree(pkg, ignore_errors=True)
res = {"log": BASE}
tmp = Path(tempfile.mkdtemp(prefix="rkr1r3_"))
try:
    issuer_pub = generate_key(tmp / "issuer.pem")
    generate_key(tmp / "other.pem")
    ops.mint(model, out=pkg, name="HuggingFaceTB/SmolLM2-135M@93efa2f097 (AIBOM-N RKR1 test)", license="apache-2.0",
             key_path=tmp / "issuer.pem")
    res["issuer_pubkey"] = issuer_pub
    res["manifest_sha256"] = hashlib.sha256((pkg / "manifest.json").read_bytes()).hexdigest()
    t = time.time()
    try:
        sub = rekor.submit(pkg, tmp / "issuer.pem", BASE, confirm=True)
    except Exception as e:
        body = getattr(getattr(e, "response", None), "text", "")
        res["submit_error"] = f"{type(e).__name__}: {str(e)[:300]} {body[:500]}"
        json.dump(res, open(out, "w"), indent=1)
        print(res["submit_error"])
        sys.exit(1)
    res["submit"] = {**sub, "seconds": round(time.time() - t, 2)}
    pub = rekor.public_key(BASE)
    res["staging_pubkey_sha256"] = hashlib.sha256(pub).hexdigest()
    res["package_signature_ok"] = verify_package(pkg)["ok"]                  # rekor.json sits outside the signature
    res["genuine"] = rekor.verify_package(pkg, pub)
    # changed manifest: same Rekor record, manifest edited and re-signed by the same issuer
    a = W / "r3_changed"
    shutil.rmtree(a, ignore_errors=True)
    shutil.copytree(pkg, a)
    m = read_manifest(a)
    m["model"]["license"] = "other"
    write_manifest(a, m, load_key(tmp / "issuer.pem"))
    res["changed_manifest"] = rekor.verify_package(a, pub)
    # same manifest content re-signed by another key, genuine rekor.json kept
    b = W / "r3_other_key"
    shutil.rmtree(b, ignore_errors=True)
    shutil.copytree(pkg, b)
    write_manifest(b, read_manifest(b), load_key(tmp / "other.pem"))
    res["other_key"] = rekor.verify_package(b, pub)
    # fetch the entry back from the log by uuid and verify it independently of the stored copy
    u, e = rekor.get_entry(BASE, uuid=json.loads((pkg / "rekor.json").read_text())["uuid"])
    res["refetched"] = rekor.verify_entry(u, e, pub)
finally:
    shutil.rmtree(tmp)                                                       # keys never outlive the run
res["R-3"] = (res.get("genuine", {}).get("ok") is True and res.get("refetched", {}).get("ok") is True
              and res.get("changed_manifest", {}).get("ok") is False and res.get("other_key", {}).get("ok") is False)
json.dump(res, open(out, "w"), indent=1, default=str)
print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk in ("ok", "errors", "uuid", "log_index")})
                  for k, v in res.items()}, indent=1, default=str))
