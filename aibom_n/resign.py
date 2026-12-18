"""Re-sign packages with a new publisher key, and record the key change (dev17).

A re-signed package keeps its ledger and every pinned file. Only `publisher_pubkey` and `signature` change, plus a
`resigned` record that names the previous key. Before signing, the package must verify: its signature must be valid
and every pinned file must match its hash. The new package is written as a copy. The source is not changed. Old
inclusion proofs (`transparency.json`, `rekor.json`) are left out of the copy, because they commit to the old
manifest. The new manifest has to be entered in the log again.

A derived package names its master's key in `derived_from.master_publisher_pubkey`. When the master is re-signed by
the same publisher, `rekey_from` maps that old key to the new one.

A key-rotation statement lists the packages that moved from the old key to the new one, with their old and new
manifest hashes. It is signed by the new key (`signatures.new`), then countersigned by the old key
(`signatures.old`). A verifier who trusted the old key can then follow the move.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from . import __version__
from .manifest import MANIFEST, UNSIGNED, canonical, now, public_hex, read_manifest, verify_package

ROTATION_TYPE = "aibom-n/key-rotation/v1"


class ResignError(ValueError):
    pass


def manifest_sha256(pkg) -> str:
    return hashlib.sha256((Path(pkg) / MANIFEST).read_bytes()).hexdigest()


def resign(src, out, key: Ed25519PrivateKey, expect_old_pubkey: str | None = None,
           rekey_from: str | None = None) -> dict:
    src, out = Path(src), Path(out)
    if out.exists():
        raise ResignError(f"{out} already exists")
    chk = verify_package(src)
    if not chk["signed"] or not chk["signature_valid"] or not chk["files_ok"]:
        raise ResignError(f"{src}: package does not verify ({chk['file_errors'] or 'bad or missing signature'})")
    m = read_manifest(src)
    old = m["publisher_pubkey"]
    if expect_old_pubkey and old != expect_old_pubkey.lower():
        raise ResignError(f"{src}: signed by {old}, expected {expect_old_pubkey}")
    new = public_hex(key)
    if new == old:
        raise ResignError(f"{src}: already signed by this key")
    shutil.copytree(src, out, ignore=lambda d, names: [n for n in names if Path(d) == src and n in UNSIGNED])
    body = {k: v for k, v in m.items() if k != "signature"}
    der = body.get("derived_from")
    rk = (rekey_from or old).lower()
    if isinstance(der, dict) and der.get("master_publisher_pubkey") == rk:
        der = dict(der)
        der["master_publisher_pubkey"] = new
        der["master_publisher_pubkey_previous"] = rk
        body["derived_from"] = der
    prev = list(body.get("resigned_history", []))
    if "resigned" in body:
        prev.append(body.pop("resigned"))
    if prev:
        body["resigned_history"] = prev
    body["resigned"] = {"previous_pubkey": old, "time": now(), "tool": f"aibom-n {__version__}"}
    body["publisher_pubkey"] = new
    body["signature"] = {"alg": "Ed25519", "value": key.sign(canonical(body)).hex()}
    (out / MANIFEST).write_text(json.dumps(body, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    after = verify_package(out, new)
    if not after["ok"]:
        raise ResignError(f"{out}: re-signed package does not verify: {after}")
    return {"package": str(out), "old_pubkey": old, "new_pubkey": new,
            "old_manifest_sha256": manifest_sha256(src), "new_manifest_sha256": manifest_sha256(out)}


def _body(stmt: dict) -> bytes:
    b = {k: v for k, v in stmt.items() if k != "signatures"}
    return json.dumps(b, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def rotation_statement(old_pubkey: str, new_key: Ed25519PrivateKey, packages: list[dict],
                       reason: str = "provisional key replaced by operating key") -> dict:
    stmt = {"type": ROTATION_TYPE, "old_pubkey": old_pubkey.lower(), "new_pubkey": public_hex(new_key),
            "time": now(), "reason": reason, "tool": f"aibom-n {__version__}",
            "packages": [{k: p[k] for k in ("id", "old_manifest_sha256", "new_manifest_sha256") if k in p}
                         for p in packages]}
    stmt["signatures"] = {"new": new_key.sign(_body(stmt)).hex()}
    return stmt


def rotation_cosign(stmt: dict, old_key: Ed25519PrivateKey) -> dict:
    if public_hex(old_key) != stmt["old_pubkey"]:
        raise ResignError("this key is not the statement's old key")
    out = dict(stmt)
    out["signatures"] = dict(stmt.get("signatures", {}))
    out["signatures"]["old"] = old_key.sign(_body(stmt)).hex()
    return out


def rotation_verify(stmt: dict) -> dict:
    res = {"type_ok": stmt.get("type") == ROTATION_TYPE}
    for who, keyf in (("new", "new_pubkey"), ("old", "old_pubkey")):
        sig = (stmt.get("signatures") or {}).get(who)
        try:
            Ed25519PublicKey.from_public_bytes(bytes.fromhex(stmt[keyf])).verify(bytes.fromhex(sig), _body(stmt))
            res[f"{who}_signature_valid"] = True
        except (InvalidSignature, ValueError, KeyError, TypeError):
            res[f"{who}_signature_valid"] = False
    res["ok"] = res["type_ok"] and res["new_signature_valid"] and res["old_signature_valid"]
    res["packages"] = len(stmt.get("packages", []))
    return res
