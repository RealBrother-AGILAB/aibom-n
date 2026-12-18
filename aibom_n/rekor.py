"""Sigstore Rekor bridge (RKR1): verify Rekor entries offline, and (only on explicit request) enter a package.

Verification of an entry, given the Rekor log's public key (ECDSA P-256):
  * inclusion: leaf = SHA-256(0x00 || entry body), audit path to the proof's root (RFC 6962, same code as translog)
  * checkpoint: the signed note (origin, size, root) is signed by the log key, and names the same size and root
  * signed entry timestamp (SET): the log key's signature over canonical JSON {body, integratedTime, logID, logIndex}

Submission (`submit`) enters the package's manifest.json in the public log as a `dsse` entry (a DSSE envelope signed
with the issuer's Ed25519 key; the log keeps the manifest's hash, the signature and the public key, not the manifest). A public log entry cannot be removed, so `submit` refuses unless `confirm=True`.
The response is kept in the package as `rekor.json` (outside the signature, like transparency.json).
"""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from .translog import verify_inclusion

PUBLIC = "https://rekor.sigstore.dev"
STAGING = "https://rekor.sigstage.dev"
REKOR_FILE = "rekor.json"


def _get(url: str, timeout: int = 60):
    import requests
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return r


def public_key(base: str = PUBLIC) -> bytes:
    return _get(f"{base}/api/v1/log/publicKey").content


def get_entry(base: str = PUBLIC, log_index: int | None = None, uuid: str | None = None) -> tuple[str, dict]:
    url = f"{base}/api/v1/log/entries/{uuid}" if uuid else f"{base}/api/v1/log/entries?logIndex={log_index}"
    d = _get(url).json()
    return next(iter(d.items()))


def _ecdsa_ok(pub_pem: bytes, sig: bytes, msg: bytes) -> bool:
    try:
        serialization.load_pem_public_key(pub_pem).verify(sig, msg, ec.ECDSA(hashes.SHA256()))
        return True
    except (InvalidSignature, ValueError):
        return False


def parse_checkpoint(cp: str) -> dict:
    """C2SP signed note: body lines (origin, size, base64 root, extensions...), blank line, signature lines."""
    body, _, sigs = cp.partition("\n\n")
    lines = body.split("\n")
    out = {"text": body + "\n", "origin": lines[0], "size": int(lines[1]), "root": base64.b64decode(lines[2]),
           "signatures": []}
    for ln in sigs.strip("\n").split("\n"):
        if not ln.startswith("— "):
            continue
        name, b64 = ln[2:].rsplit(" ", 1)
        raw = base64.b64decode(b64)
        out["signatures"].append({"name": name, "key_hint": raw[:4].hex(), "sig": raw[4:]})
    return out


def verify_entry(uuid: str, entry: dict, pub_pem: bytes) -> dict:
    errors = []
    body = base64.b64decode(entry["body"])
    lh = hashlib.sha256(b"\x00" + body).digest()
    if not uuid.endswith(lh.hex()):
        errors.append("entry uuid does not end with the leaf hash of its body")
    proof = entry["verification"]["inclusionProof"]
    root = bytes.fromhex(proof["rootHash"])
    if not verify_inclusion(lh, int(proof["logIndex"]), int(proof["treeSize"]), [bytes.fromhex(h) for h in proof["hashes"]], root):
        errors.append("inclusion proof does not lead to the root")
    cp = parse_checkpoint(proof["checkpoint"])
    if cp["size"] != int(proof["treeSize"]) or cp["root"] != root:
        errors.append("checkpoint names another size or root than the proof")
    if not any(_ecdsa_ok(pub_pem, s["sig"], cp["text"].encode()) for s in cp["signatures"]):
        errors.append("checkpoint is not signed by the log key")
    set_payload = json.dumps({"body": entry["body"], "integratedTime": entry["integratedTime"], "logID": entry["logID"],
                              "logIndex": entry["logIndex"]}, sort_keys=True, separators=(",", ":")).encode()
    if not _ecdsa_ok(pub_pem, base64.b64decode(entry["verification"]["signedEntryTimestamp"]), set_payload):
        errors.append("signed entry timestamp does not verify")
    return {"ok": not errors, "errors": errors, "log_index": entry["logIndex"], "shard_index": proof["logIndex"],
            "tree_size": proof["treeSize"], "integrated_time": entry["integratedTime"], "kind": json.loads(body).get("kind")}


# ---- packages ---------------------------------------------------------------------------------------------------

def rekord_body(pkg, key_path) -> dict:
    """Proposed entry: manifest.json bytes signed (Ed25519) by the issuer; the PEM public key as x509 format."""
    from .manifest import MANIFEST, load_key
    key = load_key(key_path)
    data = (Path(pkg) / MANIFEST).read_bytes()
    pem = key.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    return {"apiVersion": "0.0.1", "kind": "rekord", "spec": {
        "signature": {"format": "x509", "content": base64.b64encode(key.sign(data)).decode(),
                      "publicKey": {"content": base64.b64encode(pem).decode()}},
        "data": {"content": base64.b64encode(data).decode()}}}


PAYLOAD_TYPE = "application/vnd.aibom-n.manifest+json"


def pae(payload_type: str, payload: bytes) -> bytes:
    """DSSE pre-authentication encoding."""
    t = payload_type.encode()
    return b"DSSEv1 %d %s %d %s" % (len(t), t, len(payload), payload)


def dsse_body(pkg, key_path) -> dict:
    """Proposed `dsse` entry: a DSSE envelope over manifest.json signed (Ed25519) by the issuer. Rekor keeps only the
    payload and envelope hashes, the signature and the public key, not the manifest itself."""
    from .manifest import MANIFEST, load_key
    key = load_key(key_path)
    data = (Path(pkg) / MANIFEST).read_bytes()
    pem = key.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    env = {"payloadType": PAYLOAD_TYPE, "payload": base64.b64encode(data).decode(),
           "signatures": [{"keyid": "", "sig": base64.b64encode(key.sign(pae(PAYLOAD_TYPE, data))).decode()}]}
    return {"apiVersion": "0.0.1", "kind": "dsse", "spec": {"proposedContent": {
        "envelope": json.dumps(env), "verifiers": [base64.b64encode(pem).decode()]}}}


def submit(pkg, key_path, base: str = PUBLIC, confirm: bool = False, kind: str = "dsse") -> dict:
    """Enter the package in a public Rekor log. Permanent and public: refused unless confirm=True.
    kind "dsse" (default: only hashes of the manifest are stored) or "rekord" (the manifest itself; not accepted by
    every Rekor server)."""
    if not confirm:
        raise PermissionError("submitting to a public Rekor log is permanent; call with confirm=True")
    import requests
    body = dsse_body(pkg, key_path) if kind == "dsse" else rekord_body(pkg, key_path)
    r = requests.post(f"{base}/api/v1/log/entries", json=body, timeout=60)
    r.raise_for_status()
    uuid, entry = next(iter(r.json().items()))
    if "inclusionProof" not in entry.get("verification", {}):
        uuid, entry = get_entry(base, uuid=uuid)
    (Path(pkg) / REKOR_FILE).write_text(json.dumps({"base": base, "uuid": uuid, "entry": entry}, indent=1), encoding="utf-8", newline="\n")
    return {"uuid": uuid, "log_index": entry["logIndex"]}


def verify_package(pkg, pub_pem: bytes) -> dict:
    """Check that the package's rekor.json is a valid entry for exactly this manifest and issuer key."""
    from .manifest import MANIFEST, read_manifest
    pkg = Path(pkg)
    rec = json.loads((pkg / REKOR_FILE).read_text(encoding="utf-8"))
    r = verify_entry(rec["uuid"], rec["entry"], pub_pem)
    body = json.loads(base64.b64decode(rec["entry"]["body"]))
    spec = body.get("spec", {})
    m = read_manifest(pkg)
    data = (pkg / MANIFEST).read_bytes()
    if body.get("kind") == "dsse":
        data_hash = spec.get("payloadHash", {}).get("value")
        sigs = spec.get("signatures") or [{}]
        pem = base64.b64decode(sigs[0].get("verifier", ""))
        sig = base64.b64decode(sigs[0].get("signature", ""))
        signed = pae(PAYLOAD_TYPE, data)
    else:
        data_hash = spec.get("data", {}).get("hash", {}).get("value")
        pem = base64.b64decode(spec.get("signature", {}).get("publicKey", {}).get("content", ""))
        sig = base64.b64decode(spec.get("signature", {}).get("content", ""))
        signed = data
    if data_hash != hashlib.sha256(data).hexdigest():
        r["errors"].append("Rekor entry is for another manifest")
    raw = None
    try:
        k = serialization.load_pem_public_key(pem)
        raw = k.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
        k.verify(sig, signed)                                  # the logged signature covers this manifest
    except Exception:
        r["errors"].append("logged signature does not verify over this manifest")
    if raw != m.get("publisher_pubkey"):
        r["errors"].append("Rekor entry was made with another issuer key")
    r["ok"] = not r["errors"]
    return r
