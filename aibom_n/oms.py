"""OpenSSF model signing (OMS) bridge (dev20, BRG1).

An OMS signature (model-signing, sigstore bundle with a DSSE envelope over an in-toto statement) lists every file
of the model directory with its SHA-256. An AIBOM-N ledger fingerprints what is inside the weights and records the
non-weight parts. oms_check() ties the two together:

* the signature itself is verified by the model-signing library (key, certificate or Sigstore), not here;
* every signed digest is compared with the file on disk (when the model directory is given);
* every file the ledger covers is looked up in the signature: weight files by the per-file SHA-256 the manifest
  records (ledgers minted with dev20 or later) and, for older ledgers, by recomputing the origin hash from disk;
  non-weight parts by the raw SHA-256 recorded in components.json;
* files that are signed but not covered by the ledger (caches, READMEs) are listed for information.

A problem names the file. The verdict is `consistent` only when there is none.
"""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

OMS_PREDICATE_PREFIX = "https://model_signing/signature/v1"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def read_bundle(sig) -> dict:
    """Signed statement of an OMS signature file (not verified here). Returns subject, predicate type and
    {file name: (algorithm, digest)}."""
    b = json.loads(Path(sig).read_text(encoding="utf-8"))
    env = b.get("dsseEnvelope") or b
    if env.get("payloadType") != "application/vnd.in-toto+json":
        raise ValueError(f"{sig}: not a DSSE envelope over an in-toto statement")
    st = json.loads(base64.b64decode(env["payload"]))
    pt = st.get("predicateType", "")
    if not pt.startswith(OMS_PREDICATE_PREFIX):
        raise ValueError(f"{sig}: predicate type {pt!r} is not an OMS model signature")
    res = {}
    for r in (st.get("predicate") or {}).get("resources", []):
        res[r["name"]] = (r.get("algorithm", "sha256"), r["digest"])
    return {"subject": st.get("subject"), "predicate_type": pt, "resources": res,
            "serialization": (st.get("predicate") or {}).get("serialization")}


def verify_signature(model_dir, sig, public_key=None, certificate_chain=None) -> dict:
    """Delegate to model-signing (optional dependency). Returns {checked, valid, method, error}."""
    if public_key is None and certificate_chain is None:
        return {"checked": False, "valid": None, "method": None, "error": None}
    try:
        from model_signing import verifying
    except ImportError as e:            # pragma: no cover - depends on the environment
        return {"checked": False, "valid": None, "method": None, "error": f"model-signing not installed: {e}"}
    cfg = verifying.Config()
    if public_key is not None:
        cfg = cfg.use_elliptic_key_verifier(public_key=str(public_key))
        method = "elliptic-key"
    else:
        cfg = cfg.use_certificate_verifier(certificate_chain=[str(certificate_chain)])
        method = "certificate"
    try:
        cfg.verify(str(model_dir), str(sig))
        return {"checked": True, "valid": True, "method": method, "error": None}
    except Exception as e:  # noqa: BLE001 - the library raises several types
        return {"checked": True, "valid": False, "method": method, "error": f"{type(e).__name__}: {e}"[:500]}


def _ledger_files(pkg: Path, m: dict) -> dict[str, dict]:
    """File name -> {role, sha256 or None} for the files the ledger covers."""
    out: dict[str, dict] = {}
    for fn, h in (m["model"].get("files") or {}).items():
        out[fn] = {"role": "weights", "sha256": h}
    from .components import read as read_components
    for key, c in (read_components(pkg) or {}).items():
        files = c.get("files") or []
        for fn in files:
            out.setdefault(fn, {"role": f"component:{key}",
                                "sha256": c.get("sha256_raw") if len(files) == 1 else None})
    return out


def oms_check(sig, pkg, pubkey: str | None = None, model_dir=None, oms_public_key=None,
              oms_certificate=None) -> dict:
    from .manifest import read_manifest, verify_package
    pkg = Path(pkg)
    m = read_manifest(pkg)
    out: dict = {"package": str(pkg), "model": m["model"]["name"], "signature_file": str(sig)}
    out["ledger_signature"] = verify_package(pkg, pubkey)
    b = read_bundle(sig)
    res = b["resources"]
    out["oms"] = {"predicate_type": b["predicate_type"], "files_signed": len(res)}
    if model_dir is not None:
        out["oms_signature"] = verify_signature(model_dir, sig, oms_public_key, oms_certificate)
    else:
        out["oms_signature"] = {"checked": False, "valid": None, "method": None,
                                "error": "no model directory: signature not checked"}
    led = _ledger_files(pkg, m)
    disk = {}
    root = Path(model_dir) if model_dir is not None else None
    problems: list[dict] = []
    rows = []
    for fn in sorted(set(res) | set(led)):
        alg, dg = res.get(fn, (None, None))
        lf = led.get(fn)
        row = {"file": fn, "role": lf["role"] if lf else "not in ledger", "oms_sha256": dg,
               "ledger_sha256": lf["sha256"] if lf else None}
        if alg not in (None, "sha256"):
            row["note"] = f"signed with {alg}; only sha256 is compared"
        if root is not None:
            f = root / fn
            row["disk_sha256"] = disk[fn] = _sha256(f) if f.is_file() else None
            if dg and alg == "sha256":
                if row["disk_sha256"] is None:
                    problems.append({"file": fn, "issue": "signed but missing on disk"})
                elif row["disk_sha256"] != dg:
                    problems.append({"file": fn, "issue": "file differs from the signed digest"})
        if lf:
            if dg is None:
                problems.append({"file": fn, "issue": "covered by the ledger but not signed"})
            elif lf["sha256"] and alg == "sha256" and lf["sha256"] != dg:
                problems.append({"file": fn, "issue": "signed digest differs from the ledger record"})
            if root is not None and lf["sha256"] and row.get("disk_sha256") and lf["sha256"] != row["disk_sha256"]:
                problems.append({"file": fn, "issue": "file differs from the ledger record"})
        rows.append(row)
    # ledgers without per-file weight hashes: tie the signed weight files to the ledger through the origin hash
    if not m["model"].get("files"):
        weights = sorted(fn for fn in res if fn.endswith((".safetensors", ".gguf")) and "/" not in fn)
        out["weights_by_origin_hash"] = {"files": weights}
        if root is None:
            out["weights_by_origin_hash"]["checked"] = False
        else:
            from .formats import open_model
            got = open_model(root).origin_hash()
            ok = got == m["model"].get("origin_hash")
            out["weights_by_origin_hash"].update({"checked": True, "match": ok, "origin_hash": got})
            if not ok:
                for fn in weights or ["(weights)"]:
                    problems.append({"file": fn, "issue": "weights differ from the ledger (origin hash)"})
            for r in rows:
                if r["file"] in weights:
                    r["role"] = "weights (origin hash)"
    seen = set()
    problems = [p for p in problems if not ((p["file"], p["issue"]) in seen or seen.add((p["file"], p["issue"])))]
    sig_ok = out["oms_signature"]["valid"] is not False
    out["files"] = rows
    out["unledgered_signed_files"] = sorted(r["file"] for r in rows if r["role"] == "not in ledger" and r["oms_sha256"])
    out["problems"] = problems
    out["problem_files"] = sorted({p["file"] for p in problems})
    out["verdict"] = "consistent" if (not problems and sig_ok and out["ledger_signature"].get("ok", False)) \
        else "inconsistent"
    return out
