"""Tier 3 lineage report and CycloneDX 1.6 / 1.7 export.

Property names follow the `aibom-n` namespace of the CycloneDX property taxonomy (docs/taxonomy/aibom-n.md):
segments are separated by ":" and contain only ASCII letters, digits, "-" and "_" (dev16; dev15 and earlier wrote
`aibom-n:slots.<kind>`, now `aibom-n:slots:<kind>`)."""
from __future__ import annotations

import json
import uuid
from collections import Counter
from pathlib import Path

from . import __version__
from .ledger import LEDGER_FILE, Ledger
from .manifest import LOCK, now, read_manifest, sha256_file
from .slots import SlotId, Status, UnitType

# Licences emitted as SPDX ids; anything else goes out as a licence name.
SPDX_IDS = {"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "CC-BY-4.0", "CC-BY-SA-4.0", "CC-BY-NC-4.0",
            "CC-BY-NC-SA-4.0", "GPL-2.0-only", "GPL-3.0-only", "LGPL-3.0-only", "AGPL-3.0-only", "MPL-2.0",
            "CreativeML-OpenRAIL-M", "Unlicense", "CC0-1.0"}


def lineage(pkg) -> dict:
    """Share of slots (or layers) per origin, licences, revoked/transplanted counts."""
    pkg = Path(pkg)
    m = read_manifest(pkg)
    led = Ledger.read(pkg / LEDGER_FILE)
    origins = {o["ref"]: o for o in m["origins"]}
    core = [SlotId.from_uid(int(u)).unit_type not in (UnitType.TENSOR,) for u in led.slot_uid]
    counts = Counter(int(r) for r, c in zip(led.origin_ref, core) if c)
    total = sum(counts.values()) or 1
    by_origin = []
    for r, n in counts.most_common():
        o = origins.get(r, {"name": f"ref {r}", "license": "unknown", "origin_hash": None})
        by_origin.append({"ref": r, "name": o["name"], "license": o.get("license", "unknown"),
                          "origin_hash": o.get("origin_hash"), "slots": n, "slot_share": round(n / total, 4)})
    out = {
        "model": m["model"]["name"],
        "spec": m.get("spec"),
        "ledger_level": m.get("ledger_level", "slot"),
        "slots": len(led),
        "by_origin": by_origin,
        "licenses": sorted({o.get("license", "unknown") for o in m["origins"]}),
        "revoked_slots": int(((led.status_flag & Status.REVOKED) > 0).sum()),
        "transplanted_slots": int(((led.status_flag & Status.TRANSPLANTED) > 0).sum()),
    }
    if "lineage_share" in m:
        out["parameter_weighted_share"] = m["lineage_share"]
    lock = pkg / LOCK
    if lock.exists():
        lk = json.loads(lock.read_text())
        out["assembly"] = {"mode": lk.get("deployment_mode"), "method": lk.get("merge_method"),
                           "attribution": lk.get("attribution")}
    return out


_SPDX_BY_LOWER = {i.lower(): i for i in SPDX_IDS}
SPEC_VERSIONS = ("1.6", "1.7")


def _license(lic: str | None) -> list[dict]:
    if not lic or lic in ("unknown", "see origins"):
        return []
    sid = _SPDX_BY_LOWER.get(lic.lower())          # "apache-2.0" (Hugging Face style) -> "Apache-2.0"
    return [{"license": {"id": sid}}] if sid else [{"license": {"name": lic}}]


def _hashes(h: str | None) -> list[dict]:
    return [{"alg": "SHA-256", "content": h}] if h else []


def cyclonedx(pkg, spec_version: str = "1.6") -> dict:
    if spec_version not in SPEC_VERSIONS:
        raise ValueError(f"spec_version must be one of {SPEC_VERSIONS}")
    pkg = Path(pkg)
    m = read_manifest(pkg)
    lin = lineage(pkg)
    model = m["model"]
    seed = model.get("origin_hash") or sha256_file(pkg / LEDGER_FILE)
    serial = f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, 'aibom-n:' + seed)}"
    share = {o["ref"]: o["slot_share"] for o in lin["by_origin"]}
    wshare = m.get("lineage_share", {})
    ancestors = []
    for o in m["origins"]:
        if o["ref"] == 0:
            continue
        a = {"type": "machine-learning-model", "bom-ref": f"origin-{o['ref']}", "name": o["name"]}
        if o.get("origin_hash"):
            a["hashes"] = _hashes(o["origin_hash"])
        lic = _license(o.get("license"))
        if lic:
            a["licenses"] = lic
        props = [{"name": "aibom-n:slot_share", "value": str(share.get(o["ref"], 0.0))}]
        if o["name"] in wshare:
            props.append({"name": "aibom-n:parameter_weighted_share", "value": str(wshare[o["name"]])})
        a["properties"] = props
        ancestors.append(a)
    comp = {"type": "machine-learning-model", "bom-ref": "model", "name": model["name"]}
    if model.get("origin_hash"):
        comp["hashes"] = _hashes(model["origin_hash"])
    lic = _license(model.get("license"))
    if lic:
        comp["licenses"] = lic
    if ancestors:
        comp["pedigree"] = {"ancestors": ancestors}
    props = [
        {"name": "aibom-n:spec", "value": m.get("spec", "")},
        {"name": "aibom-n:ledger_sha256", "value": sha256_file(pkg / LEDGER_FILE)},
        {"name": "aibom-n:slots", "value": str(lin["slots"])},
        {"name": "aibom-n:ledger_level", "value": lin["ledger_level"]},
        {"name": "aibom-n:revoked_slots", "value": str(lin["revoked_slots"])},
        {"name": "aibom-n:transplanted_slots", "value": str(lin["transplanted_slots"])},
    ]
    if m.get("publisher_pubkey"):
        props.append({"name": "aibom-n:publisher_pubkey_ed25519", "value": m["publisher_pubkey"]})
    for k, v in (m.get("slots") or {}).items():
        props.append({"name": f"aibom-n:slots:{k}", "value": str(v)})
    sk = m.get("sketch") or {}
    if sk.get("alg"):
        props.append({"name": "aibom-n:sketch:alg", "value": str(sk["alg"])})
    if (sk.get("canonical") or {}).get("version") is not None:
        props.append({"name": "aibom-n:sketch:canonical_version", "value": str(sk["canonical"]["version"])})
    if isinstance(model.get("tie_word_embeddings"), bool):
        props.append({"name": "aibom-n:tie_word_embeddings", "value": str(model["tie_word_embeddings"]).lower()})
    der = m.get("derived_from") or {}
    if der.get("verdict_against_master"):
        props += [{"name": "aibom-n:derived_from:verdict", "value": str(der["verdict_against_master"])},
                  {"name": "aibom-n:derived_from:origin_sha256", "value": str(der.get("master_origin_hash") or "")},
                  {"name": "aibom-n:derived_from:mismatched_slots", "value": str(der.get("mismatched_slots", ""))}]
        if der.get("master_publisher_pubkey"):
            props.append({"name": "aibom-n:derived_from:publisher_pubkey_ed25519",
                          "value": str(der["master_publisher_pubkey"])})
    comp["properties"] = props
    from .components import read as read_components
    parts = []
    for k, c in sorted((read_components(pkg) or {}).items()):
        e = {"type": "file" if c["kind"] in ("remote_code", "pickle", "executable") else "data",
             "bom-ref": f"component-{k}", "name": k,
             "hashes": [{"alg": "SHA-256", "content": c.get("sha256_raw") or c["hash"]}],
             "properties": [{"name": "aibom-n:component_kind", "value": c["kind"]},
                            {"name": "aibom-n:canonical_sha256", "value": c["hash"]},
                            {"name": "aibom-n:files", "value": ",".join(c["files"])}]}
        parts.append(e)
    if parts:
        comp["components"] = parts
    return {
        "$schema": f"http://cyclonedx.org/schema/bom-{spec_version}.schema.json",
        "bomFormat": "CycloneDX",
        "specVersion": spec_version,
        "serialNumber": serial,
        "version": 1,
        "metadata": {
            "timestamp": now(),
            "tools": {"components": [{"type": "application", "name": "aibom-n", "version": __version__}]},
            "component": comp,
        },
    }
