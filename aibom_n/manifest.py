"""manifest.json + Ed25519 signature chain.

The signature covers the whole manifest (canonical JSON, without the
"signature" field). The manifest pins the SHA-256 of every other file in
.aibom/ -- ledger, assembly lock, skill cards -- so one signature covers the
full package (v0.1 signed only the manifest itself).
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from . import __version__

SPEC = "aibom-n/0.2-draft"
MANIFEST = "manifest.json"
LEDGER = "ledger.parquet"
LOCK = "assembly.lock.json"
TRANSPARENCY = "transparency.json"   # log inclusion proof: added after signing, commits to the manifest itself
UNSIGNED = (MANIFEST, TRANSPARENCY, "rekor.json")   # rekor.json: Rekor entry (RKR1), also after signing


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(obj: dict) -> bytes:
    body = {k: v for k, v in obj.items() if k != "signature"}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# ---- keys -----------------------------------------------------------------

def generate_key(path: str | Path, passphrase: bytes | None = None) -> str:
    """Write a new Ed25519 private key (PEM, PKCS#8). With a passphrase the file is encrypted (dev17)."""
    key = Ed25519PrivateKey.generate()
    enc = serialization.BestAvailableEncryption(passphrase) if passphrase else serialization.NoEncryption()
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, enc)
    Path(path).write_bytes(pem)
    try:
        Path(path).chmod(0o600)
    except OSError:          # e.g. some Windows file systems
        pass
    return public_hex(key)


def load_key(path: str | Path, passphrase: bytes | None = None) -> Ed25519PrivateKey:
    """Load a PEM key. An encrypted key takes the passphrase from the argument, then AIBOM_N_KEY_PASSPHRASE,
    then an interactive prompt."""
    data = Path(path).read_bytes()
    if passphrase is None and b"ENCRYPTED" in data:
        env = os.environ.get("AIBOM_N_KEY_PASSPHRASE")
        if env:
            passphrase = env.encode()
        else:
            import getpass
            passphrase = getpass.getpass(f"passphrase for {path}: ").encode()
    return serialization.load_pem_private_key(data, password=passphrase)


def public_hex(key: Ed25519PrivateKey) -> str:
    return key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()


# ---- package --------------------------------------------------------------

def file_hashes(pkg: Path) -> dict[str, str]:
    out = {}
    for p in sorted(pkg.rglob("*")):
        if p.is_file() and p.relative_to(pkg).as_posix() not in UNSIGNED:
            out[p.relative_to(pkg).as_posix()] = sha256_file(p)
    return out


def write_manifest(pkg: Path, manifest: dict, key: Ed25519PrivateKey | None) -> dict:
    manifest = dict(manifest)
    manifest["spec"] = SPEC
    manifest["tool"] = f"aibom-n {__version__}"
    manifest["files"] = file_hashes(pkg)
    manifest.pop("signature", None)
    if key is not None:
        manifest["publisher_pubkey"] = public_hex(key)
        manifest["signature"] = {"alg": "Ed25519", "value": key.sign(canonical(manifest)).hex()}
    (pkg / MANIFEST).write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    return manifest


def read_manifest(pkg: Path) -> dict:
    return json.loads((Path(pkg) / MANIFEST).read_text(encoding="utf-8"))


def verify_package(pkg: Path, trusted_pubkey: str | None = None) -> dict:
    """Tier 1 package integrity: signature + every pinned file hash."""
    pkg = Path(pkg)
    m = read_manifest(pkg)
    result = {"signed": "signature" in m, "signature_valid": False, "pubkey": m.get("publisher_pubkey"),
              "trusted_key": None, "files_ok": True, "file_errors": []}
    if result["signed"]:
        try:
            pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(m["publisher_pubkey"]))
            pub.verify(bytes.fromhex(m["signature"]["value"]), canonical(m))
            result["signature_valid"] = True
        except (InvalidSignature, ValueError, KeyError):
            result["signature_valid"] = False
    if trusted_pubkey is not None:
        result["trusted_key"] = (m.get("publisher_pubkey") == trusted_pubkey.lower())
    for rel, digest in m.get("files", {}).items():
        p = pkg / rel
        if not p.exists():
            result["files_ok"] = False
            result["file_errors"].append(f"missing: {rel}")
        elif sha256_file(p) != digest:
            result["files_ok"] = False
            result["file_errors"].append(f"hash mismatch: {rel}")
    pinned = set(m.get("files", {}))
    for p in pkg.rglob("*"):
        rel = p.relative_to(pkg).as_posix()
        if p.is_file() and rel not in UNSIGNED and rel not in pinned:
            result["files_ok"] = False
            result["file_errors"].append(f"unpinned file: {rel}")
    result["ok"] = (result["files_ok"] and (not result["signed"] or result["signature_valid"])
                    and result["trusted_key"] is not False)
    return result
