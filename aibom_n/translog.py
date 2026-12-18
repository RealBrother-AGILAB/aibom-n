"""Append-only transparency log for package issuance (SEC2), RFC 6962 / 9162 Merkle tree.

Every issued package can be entered in a log: the leaf is canonical JSON of
    {manifest_sha256, issuer_pubkey, origin_hash, model, time}
(leaf hash = SHA-256(0x00 || leaf), node = SHA-256(0x01 || left || right)). The log operator signs each tree head
(size, root, time) with its Ed25519 key. The package gets `transparency.json` with the leaf, its index, the audit path
and the signed tree head; that file sits outside the package signature because the leaf already commits to the signed
manifest. A verifier who trusts the log key recomputes the leaf from the manifest it holds, walks the audit path and
checks the tree-head signature. A package re-signed by someone else is not in the log under that manifest; if it was
entered too, `lookup` shows every issuer recorded for the same origin, earliest first.

The log is a local directory here (entries.jsonl + sth.json); hosting it is up to the operator. Entering a package in a
public Sigstore Rekor log is a separate step, see rekor.py.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from .manifest import MANIFEST, TRANSPARENCY, load_key, now, public_hex, read_manifest

FORMAT = "aibom-n transparency 1"
ENTRIES, STH = "entries.jsonl", "sth.json"


def _h(b: bytes) -> bytes:
    return hashlib.sha256(b).digest()


def leaf_hash(leaf: dict) -> bytes:
    return _h(b"\x00" + canonical_leaf(leaf))


def node_hash(a: bytes, b: bytes) -> bytes:
    return _h(b"\x01" + a + b)


def canonical_leaf(leaf: dict) -> bytes:
    return json.dumps(leaf, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def _split(n: int) -> int:
    k = 1
    while k << 1 < n:
        k <<= 1
    return k


def root(hashes: list[bytes]) -> bytes:
    """Merkle tree hash (MTH) over leaf hashes."""
    n = len(hashes)
    if n == 0:
        return _h(b"")
    if n == 1:
        return hashes[0]
    k = _split(n)
    return node_hash(root(hashes[:k]), root(hashes[k:]))


def audit_path(m: int, hashes: list[bytes]) -> list[bytes]:
    """PATH(m, D[n]) of RFC 6962 section 2.1.1."""
    n = len(hashes)
    if n <= 1:
        return []
    k = _split(n)
    if m < k:
        return audit_path(m, hashes[:k]) + [root(hashes[k:])]
    return audit_path(m - k, hashes[k:]) + [root(hashes[:k])]


def verify_inclusion(lh: bytes, index: int, size: int, path: list[bytes], rt: bytes) -> bool:
    """RFC 9162 section 2.1.3.2."""
    if index >= size:
        return False
    fn, sn, r = index, size - 1, lh
    for p in path:
        if sn == 0:
            return False
        if fn & 1 or fn == sn:
            r = node_hash(p, r)
            if not fn & 1:
                while fn and not fn & 1:
                    fn >>= 1
                    sn >>= 1
        else:
            r = node_hash(r, p)
        fn >>= 1
        sn >>= 1
    return sn == 0 and r == rt


def consistency_proof(m: int, hashes: list[bytes]) -> list[bytes]:
    """PROOF(m, D[n]) of RFC 6962 section 2.1.2."""
    def sub(m_, d, complete):
        n = len(d)
        if m_ == n:
            return [] if complete else [root(d)]
        k = _split(n)
        if m_ <= k:
            return sub(m_, d[:k], complete) + [root(d[k:])]
        return sub(m_ - k, d[k:], False) + [root(d[:k])]
    return sub(m, hashes, True) if 0 < m < len(hashes) else []


def verify_consistency(m: int, n: int, proof: list[bytes], old_root: bytes, new_root: bytes) -> bool:
    """RFC 9162 section 2.1.4.2."""
    if m == n:
        return not proof and old_root == new_root
    if m == 0 or m > n or not proof:
        return False
    path = list(proof)
    if m & (m - 1) == 0:                         # m is a power of two: old root is the first node
        path = [old_root] + path
    fn, sn = m - 1, n - 1
    while fn & 1:
        fn >>= 1
        sn >>= 1
    fr = sr = path[0]
    for c in path[1:]:
        if sn == 0:
            return False
        if fn & 1 or fn == sn:
            fr = node_hash(c, fr)
            sr = node_hash(c, sr)
            if not fn & 1:
                while fn and not fn & 1:
                    fn >>= 1
                    sn >>= 1
        else:
            sr = node_hash(sr, c)
        fn >>= 1
        sn >>= 1
    return fr == old_root and sr == new_root and sn == 0


# ---- the log ----------------------------------------------------------------

def _entries(log_dir: Path) -> list[dict]:
    p = Path(log_dir) / ENTRIES
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def _sth_body(size: int, rt: bytes, time: str, log_pub: str) -> bytes:
    return json.dumps({"format": FORMAT, "log_pubkey": log_pub, "root": rt.hex(), "size": size, "time": time},
                      sort_keys=True, separators=(",", ":")).encode()


def leaf_for(pkg: Path, time: str | None = None) -> dict:
    pkg = Path(pkg)
    m = read_manifest(pkg)
    return {"manifest_sha256": hashlib.sha256((pkg / MANIFEST).read_bytes()).hexdigest(),
            "issuer_pubkey": m.get("publisher_pubkey"), "origin_hash": m["model"]["origin_hash"],
            "model": m["model"]["name"], "time": time or now()}


def append(log_dir, pkg, log_key_path) -> dict:
    """Enter a signed package in the log and write its inclusion proof into the package."""
    log_dir, pkg = Path(log_dir), Path(pkg)
    if "signature" not in read_manifest(pkg):
        raise ValueError("only signed packages can be logged")
    log_dir.mkdir(parents=True, exist_ok=True)
    key = load_key(log_key_path)
    log_pub = public_hex(key)
    leaf = leaf_for(pkg)
    with open(log_dir / ENTRIES, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(canonical_leaf(leaf).decode() + "\n")
    hashes = [leaf_hash(e) for e in _entries(log_dir)]
    size, idx = len(hashes), len(hashes) - 1
    rt = root(hashes)
    t = now()
    sth = {"size": size, "root": rt.hex(), "time": t, "log_pubkey": log_pub,
           "signature": key.sign(_sth_body(size, rt, t, log_pub)).hex()}
    (log_dir / STH).write_text(json.dumps(sth, indent=1), encoding="utf-8", newline="\n")
    proof = {"format": FORMAT, "leaf": leaf, "index": idx, "audit_path": [h.hex() for h in audit_path(idx, hashes)],
             "sth": sth}
    (pkg / TRANSPARENCY).write_text(json.dumps(proof, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    return {"index": idx, "size": size, "root": rt.hex()}


def check_sth(sth: dict, trusted_log_pubkey: str) -> bool:
    if sth.get("log_pubkey", "").lower() != trusted_log_pubkey.lower():
        return False
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(trusted_log_pubkey)).verify(
            bytes.fromhex(sth["signature"]), _sth_body(sth["size"], bytes.fromhex(sth["root"]), sth["time"],
                                                       sth["log_pubkey"]))
        return True
    except (InvalidSignature, ValueError, KeyError):
        return False


def lookup(log_dir, origin_hash: str) -> list[dict]:
    """Every logged issuance of one origin, in log order (index, issuer, manifest, time)."""
    return [{"index": i, **e} for i, e in enumerate(_entries(log_dir)) if e.get("origin_hash") == origin_hash]


def verify(pkg, trusted_log_pubkey: str, log_dir=None, rotations: list[dict] | None = None) -> dict:
    """Check the package's inclusion proof against a trusted log key; with the log at hand, also check that the proof's
    tree head is consistent with the log's latest one and list other issuers of the same origin."""
    pkg = Path(pkg)
    out = {"ok": False, "errors": []}
    pf = pkg / TRANSPARENCY
    if not pf.exists():
        out["errors"].append("no transparency proof in the package")
        return out
    proof = json.loads(pf.read_text(encoding="utf-8"))
    leaf = dict(proof["leaf"])
    cur = leaf_for(pkg, time=leaf.get("time"))
    for f in ("manifest_sha256", "issuer_pubkey", "origin_hash", "model"):
        if leaf.get(f) != cur[f]:
            out["errors"].append(f"proof leaf does not match this package: {f}")
    sth = proof["sth"]
    if not check_sth(sth, trusted_log_pubkey):
        out["errors"].append("tree head is not signed by the trusted log key")
    if not verify_inclusion(leaf_hash(leaf), proof["index"], sth["size"], [bytes.fromhex(h) for h in proof["audit_path"]],
                            bytes.fromhex(sth["root"])):
        out["errors"].append("audit path does not lead to the signed root")
    out.update({"index": proof["index"], "tree_size": sth["size"], "logged_at": leaf.get("time")})
    if log_dir is not None:
        ents = _entries(log_dir)
        hashes = [leaf_hash(e) for e in ents]
        latest = json.loads((Path(log_dir) / STH).read_text(encoding="utf-8"))
        if not check_sth(latest, trusted_log_pubkey):
            out["errors"].append("log's latest tree head is not signed by the trusted log key")
        if root(hashes) != bytes.fromhex(latest["root"]) or len(hashes) != latest["size"]:
            out["errors"].append("log entries do not match the log's latest tree head")
        if sth["size"] <= len(hashes):
            cp = consistency_proof(sth["size"], hashes)
            if not verify_consistency(sth["size"], len(hashes), cp, bytes.fromhex(sth["root"]), root(hashes)):
                out["errors"].append("proof tree head is not consistent with the log (history rewritten)")
        else:
            out["errors"].append("proof tree head is newer than the log")
        same = lookup(log_dir, leaf["origin_hash"])
        issuers = []
        for e in same:
            if e["issuer_pubkey"] not in issuers:
                issuers.append(e["issuer_pubkey"])
        out["issuers_of_origin"] = issuers
        out["first_issuer"] = issuers[0] if issuers else None
        out["issuer_conflict"] = len(issuers) > 1
        out["is_first_issuer"] = bool(issuers) and leaf["issuer_pubkey"] == issuers[0]
        if out["issuer_conflict"] and rotations:
            # dev17: a change of issuer is explained when valid key-rotation statements (signed by both keys) link
            # each issuer of this origin to the next one, in log order
            from .resign import rotation_verify
            links = {(r["old_pubkey"], r["new_pubkey"]) for r in rotations if rotation_verify(r)["ok"]}
            out["issuer_conflict_explained"] = all((a, b) in links for a, b in zip(issuers, issuers[1:]))
    out["ok"] = not out["errors"]
    return out
