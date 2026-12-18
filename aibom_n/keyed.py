"""Keyed sketches (SEC2): a second, secret projection next to the public sketch.

The public sketch uses a projection anyone can regenerate, so an attacker who knows it can change a slot inside the
projection's null space (keeping the public sketch and the norm) and pass a requantized-release check. The keyed
sketch uses a per-model projection whose seed only the issuer can derive:

    seed(unit_type) = HMAC-SHA256(issuer secret, "aibom-n keyed sketch 1" || origin_hash || unit_type byte)

The keyed sketch values are NOT published in the ledger: with open weights there are far more slots than vector
dimensions, so published keyed sketches would let anyone recover the projection by least squares. The issuer keeps
them in a separate directory (`keyed.npy`, `keyed_uids.npy`, `keyed.json`); the signed manifest commits to their
SHA-256 and to SHA-256 of every seed. To let an auditor check one model, the issuer hands over that directory plus
`seeds.json`; the auditor runs `verify-keyed`. Disclosing a model's seeds ends keyed protection for that model only.

This module holds the verify side (public build). Issuance (deriving seeds from the secret) is in the private build.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

FORMAT = "aibom-n keyed sketch 1"
SKETCH_FILE, UIDS_FILE, META_FILE, SEEDS_FILE = "keyed.npy", "keyed_uids.npy", "keyed.json", "seeds.json"


def seed_commit(seed: bytes) -> str:
    return hashlib.sha256(b"aibom-n keyed seed commit 1" + seed).hexdigest()


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_dir(d: Path, uids: np.ndarray, sk: np.ndarray, origin: str, k: int) -> dict:
    """Issuer-side store of keyed sketches (ledger order of weight slots). Returns the manifest commitment."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / SKETCH_FILE, np.ascontiguousarray(sk, dtype=np.int8), allow_pickle=False)
    np.save(d / UIDS_FILE, np.ascontiguousarray(uids, dtype=np.uint64), allow_pickle=False)
    (d / META_FILE).write_text(json.dumps({"format": FORMAT, "origin_hash": origin, "k": int(k), "n": int(len(uids))}), encoding="utf-8", newline="\n")
    return {"format": FORMAT, "k": int(k), "n": int(len(uids)),
            "sketch_sha256": _sha(d / SKETCH_FILE), "uids_sha256": _sha(d / UIDS_FILE)}


def write_seeds(path: Path, origin: str, seeds: dict[int, bytes]) -> None:
    Path(path).write_text(json.dumps({"format": FORMAT, "origin_hash": origin,
                                      "seeds": {str(int(u)): s.hex() for u, s in sorted(seeds.items())}}, indent=1), encoding="utf-8", newline="\n")


def read_dir(d: Path, commitment: dict, seeds_file: Path | None = None):
    """Load the issuer's keyed sketches and the disclosed seeds, checking both against the signed commitment."""
    d = Path(d)
    errors = []
    if _sha(d / SKETCH_FILE) != commitment.get("sketch_sha256"):
        errors.append("keyed sketch file does not match the signed commitment")
    if _sha(d / UIDS_FILE) != commitment.get("uids_sha256"):
        errors.append("keyed uid file does not match the signed commitment")
    sk = np.load(d / SKETCH_FILE, allow_pickle=False)
    uids = np.load(d / UIDS_FILE, allow_pickle=False)
    seeds_file = Path(seeds_file) if seeds_file else d / SEEDS_FILE
    sd = json.loads(seeds_file.read_text(encoding="utf-8"))
    seeds = {int(u): bytes.fromhex(h) for u, h in sd["seeds"].items()}
    for u, s in seeds.items():
        if commitment.get("seed_commits", {}).get(str(u)) != seed_commit(s):
            errors.append(f"seed for unit type {u} does not match the signed commitment")
    missing = set(commitment.get("seed_commits", {})) - {str(u) for u in seeds}
    if missing:
        errors.append(f"seeds not disclosed for unit types {sorted(missing)}")
    return uids, sk, seeds, errors
