"""Tier 3 lineage report, CycloneDX 1.6 / 1.7 export and SPDX 3.0.1 export (dev20).

Property names follow the `aibom-n` namespace of the CycloneDX property taxonomy (docs/taxonomy/aibom-n.md):
segments are separated by ":" and contain only ASCII letters, digits, "-" and "_" (dev16; dev15 and earlier wrote
`aibom-n:slots.<kind>`, now `aibom-n:slots:<kind>`)."""
from __future__ import annotations

import json
import re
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
        lk = json.loads(lock.read_text(encoding="utf-8"))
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


_NAME_RE = re.compile(r"^(?P<owner>[A-Za-z0-9][A-Za-z0-9._-]*)/(?P<repo>[A-Za-z0-9._-]+)"
                      r"(?:@(?P<rev>[A-Za-z0-9._-]+)(?::(?P<variant>[A-Za-z0-9._-]+))?)?$")
PKG_FILES = (("manifest.json", "evidence", "signed AIBOM-N manifest (Ed25519)"),
             ("ledger.parquet", "evidence", "AIBOM-N slot ledger: one fingerprint and sketch per neuron, head, KV group, "
                                            "router row, tensor and part"),
             ("components.json", "evidence", "AIBOM-N non-weight parts (tokenizer, templates, config, code)"),
             ("transparency.json", "log", "inclusion proof in the AIBOM-N transparency log (RFC 6962 Merkle tree)"))


def model_meta(m: dict) -> dict:
    """Producer, version and package URL read from the model name (`owner/repo@revision[:variant]`, the
    Hugging Face form the reference implementation writes) plus what the manifest records."""
    model = m["model"]
    out = {"name": model["name"]}
    g = _NAME_RE.match(model["name"] or "")
    if g:
        out["manufacturer"] = g["owner"]
        if g["rev"]:
            out["version"] = g["rev"] + (f":{g['variant']}" if g["variant"] else "")
            if not g["variant"] and re.fullmatch(r"[0-9a-f]{7,40}", g["rev"]):
                out["purl"] = f"pkg:huggingface/{g['owner']}/{g['repo']}@{g['rev']}"
    for k in ("architecture", "config_architectures", "n_params", "dtypes", "released", "files"):
        if model.get(k) is not None:
            out[k] = model[k]
    return out


def _transparency(pkg: Path) -> dict | None:
    f = pkg / "transparency.json"
    if not f.exists():
        return None
    t = json.loads(f.read_text(encoding="utf-8"))
    leaf, sth = t.get("leaf") or {}, t.get("sth") or {}
    return {"logged_at": leaf.get("time"), "index": t.get("index"), "tree_size": sth.get("size"),
            "root": sth.get("root"), "log_pubkey": sth.get("log_pubkey")}


def _pkg_files(pkg: Path, base_url: str | None):
    """(file name, reference type, comment, url, sha256) for the package files that exist."""
    out = []
    for fn, typ, comment in PKG_FILES:
        f = pkg / fn
        if f.exists():
            out.append((fn, typ, comment, (base_url.rstrip("/") + "/" + fn) if base_url else fn, sha256_file(f)))
    return out


def cyclonedx(pkg, spec_version: str = "1.6", base_url: str | None = None) -> dict:
    """base_url (dev20): where the package files are published; externalReferences then point there. Without it
    they are relative references (the package files next to the BOM)."""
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
    meta = model_meta(m)
    comp = {"type": "machine-learning-model", "bom-ref": "model", "name": model["name"]}
    if meta.get("manufacturer"):                                   # dev20: G7 model producer / version
        comp["manufacturer"] = {"name": meta["manufacturer"]}
    if meta.get("version"):
        comp["version"] = meta["version"]
    if meta.get("purl"):
        comp["purl"] = meta["purl"]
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
    if meta.get("manufacturer"):
        props.append({"name": "aibom-n:manufacturer_source", "value": "repository-owner"})
    if meta.get("released"):
        props.append({"name": "aibom-n:model:released", "value": str(meta["released"])})
    tr = _transparency(pkg)
    if tr:
        for k, n in (("logged_at", "logged_at"), ("index", "index"), ("tree_size", "tree_size"),
                     ("root", "root_sha256"), ("log_pubkey", "log_pubkey_ed25519")):
            if tr.get(k) is not None:
                props.append({"name": f"aibom-n:transparency:{n}", "value": str(tr[k])})
    comp["properties"] = props
    mp = {}                                                        # dev20: G7 model properties
    if meta.get("architecture"):
        mp["architectureFamily"] = str(meta["architecture"])
    if meta.get("config_architectures"):
        mp["modelArchitecture"] = ",".join(meta["config_architectures"])
    mc_props = []
    if meta.get("n_params") is not None:
        mc_props.append({"name": "aibom-n:n_params", "value": str(int(meta["n_params"]))})
    if meta.get("dtypes"):
        mc_props.append({"name": "aibom-n:dtypes", "value": ",".join(meta["dtypes"])})
    if mp or mc_props:
        comp["modelCard"] = {**({"modelParameters": mp} if mp else {}), **({"properties": mc_props} if mc_props else {})}
    refs = [{"type": typ, "url": url, "comment": comment, "hashes": _hashes(h)}
            for fn, typ, comment, url, h in _pkg_files(pkg, base_url)]
    if refs:                                                       # dev20: G7 external references
        comp["externalReferences"] = refs
    from .components import read as read_components
    parts = []
    for fn, h in sorted((meta.get("files") or {}).items()):        # dev20: weight files recorded at mint
        parts.append({"type": "file", "bom-ref": f"weights-{fn}", "name": fn, "hashes": _hashes(h),
                      "properties": [{"name": "aibom-n:component_kind", "value": "weights"}]})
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


# ---------------------------------------------------------------- SPDX 3.0.1 (dev20, BRG1)
SPDX_CONTEXT = "https://spdx.org/rdf/3.0.1/spdx-context.jsonld"


def _cdx_props_to_spdx(props: list[dict]) -> list[dict]:
    """aibom-n properties as an SPDX 3.0.1 CdxPropertiesExtension (the same names as in the CycloneDX export)."""
    if not props:
        return []
    return [{"type": "extension_CdxPropertiesExtension",
             "extension_cdxProperty": [{"type": "extension_CdxPropertyEntry", "extension_cdxPropName": p["name"],
                                        "extension_cdxPropValue": p["value"]} for p in props]}]


_PURPOSE = {"weights": "model", "remote_code": "source", "executable": "executable", "pickle": "other"}


def _spdx_time(t: str) -> str:
    """SPDX 3.0.1 dateTimeStamp: YYYY-MM-DDThh:mm:ssZ (UTC, no fraction). A bare date becomes midnight UTC."""
    from datetime import datetime, timezone
    t = str(t)
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", t):
        return t + "T00:00:00Z"
    d = datetime.fromisoformat(t.replace("Z", "+00:00"))
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return d.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _spdx_id_part(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", s).strip("-") or "x"


def spdx3(pkg, base_url: str | None = None) -> dict:
    """SPDX 3.0.1 JSON-LD: the model as an ai_AIPackage, its ancestors / master as ai_AIPackages it is
    `descendantOf`, the ledger, manifest and transparency proof as files it `hasEvidence`, its non-weight parts
    and weight files as files it `contains`, the declared licence, and the aibom-n summary properties as a
    CdxPropertiesExtension. Validate with the official SPDX 3.0.1 JSON schema and SHACL model."""
    pkg = Path(pkg)
    m = read_manifest(pkg)
    bom = cyclonedx(pkg, base_url=base_url)              # reuse the same summary and file list
    comp = bom["metadata"]["component"]
    meta = model_meta(m)
    ns = bom["serialNumber"] + "#"                       # urn:uuid:...# : stable per model
    ci = "_:creationinfo"
    g: list[dict] = []

    def el(typ, local, **kw):
        d = {"type": typ, "spdxId": ns + local, "creationInfo": ci, **kw}
        g.append(d)
        return d["spdxId"]

    def rel(local, frm, typ, to, **kw):
        return el("Relationship", local, **{"from": frm, "relationshipType": typ, "to": list(to)}, **kw)

    agent = el("SoftwareAgent", "agent-aibom-n", name="aibom-n")
    tool = el("Tool", "tool-aibom-n", name=f"aibom-n {__version__}")
    g.insert(0, {"type": "CreationInfo", "@id": ci, "specVersion": "3.0.1", "created": _spdx_time(now()),
                 "createdBy": [agent], "createdUsing": [tool]})

    def sha(h, comment=None):
        d = {"type": "Hash", "algorithm": "sha256", "hashValue": h}
        if comment:
            d["comment"] = comment
        return d

    origin_note = ("aibom-n origin hash: SHA-256 over name, dtype, shape and bytes of every tensor in sorted order "
                   "(for GGUF, of the file)")
    model = m["model"]
    mk = {"name": model["name"], "software_primaryPurpose": "model"}
    if meta.get("version"):
        mk["software_packageVersion"] = meta["version"]
    if meta.get("purl"):
        mk["software_packageUrl"] = meta["purl"]
    if meta.get("manufacturer"):
        mk["suppliedBy"] = el("Organization", "org-" + _spdx_id_part(meta["manufacturer"]), name=meta["manufacturer"])
    if meta.get("released"):
        mk["releaseTime"] = _spdx_time(meta["released"])
    if model.get("origin_hash"):
        mk["verifiedUsing"] = [sha(model["origin_hash"], origin_note)]
    types = [t for t in (meta.get("config_architectures") or []) if t] or ([meta["architecture"]] if meta.get("architecture") else [])
    if types:
        mk["ai_typeOfModel"] = types
    props = list(comp.get("properties", [])) + list((comp.get("modelCard") or {}).get("properties", []))
    if props:
        mk["extension"] = _cdx_props_to_spdx(props)
    model_id = el("ai_AIPackage", "model", **mk)

    lic = (comp.get("licenses") or [{}])[0].get("license") if comp.get("licenses") else None
    if lic:
        expr = lic.get("id") or ("LicenseRef-" + _spdx_id_part(lic.get("name", "unknown")))
        lid = el("simplelicensing_LicenseExpression", "license-model", simplelicensing_licenseExpression=expr)
        rel("rel-license", model_id, "hasDeclaredLicense", [lid])

    lin = lineage(pkg)
    share = {o["ref"]: o["slot_share"] for o in lin["by_origin"]}
    der = m.get("derived_from") or {}
    anc = []
    for o in m["origins"]:
        if o["ref"] == 0:
            continue
        ak = {"name": o["name"], "software_primaryPurpose": "model"}
        if o.get("origin_hash"):
            ak["verifiedUsing"] = [sha(o["origin_hash"], origin_note)]
        ap = [{"name": "aibom-n:slot_share", "value": str(share.get(o["ref"], 0.0))}]
        ak["extension"] = _cdx_props_to_spdx(ap)
        anc.append(el("ai_AIPackage", f"origin-{o['ref']}", **ak))
    if anc:
        kw = {}
        if der.get("verdict_against_master"):
            kw["comment"] = (f"checked against the master ledger when issued: {der['verdict_against_master']}, "
                             f"{der.get('mismatched_slots', '?')} mismatched slots")
        rel("rel-descendant", model_id, "descendantOf", anc, **kw)

    ev = []
    for fn, typ, comment, url, h in _pkg_files(pkg, base_url):
        fk = {"name": fn, "verifiedUsing": [sha(h)], "software_primaryPurpose": "evidence", "comment": comment}
        if base_url:
            fk["externalRef"] = [{"type": "ExternalRef", "externalRefType": "altDownloadLocation", "locator": [url]}]
        ev.append(el("software_File", "pkgfile-" + _spdx_id_part(fn), **fk))
    if ev:
        rel("rel-evidence", model_id, "hasEvidence", ev)

    parts = []
    for c in comp.get("components", []):
        kind = next((x["value"] for x in c.get("properties", []) if x["name"] == "aibom-n:component_kind"), "")
        pk = {"name": c["name"], "software_primaryPurpose": _PURPOSE.get(kind) or (
            "configuration" if ("config" in kind or "template" in kind) else "data")}
        if c.get("hashes"):
            pk["verifiedUsing"] = [sha(c["hashes"][0]["content"])]
        pk["extension"] = _cdx_props_to_spdx(c.get("properties", []))
        parts.append(el("software_File", "part-" + _spdx_id_part(c["bom-ref"]), **pk))
    if parts:
        rel("rel-contains", model_id, "contains", parts)

    doc = {"type": "SpdxDocument", "spdxId": ns + "document", "creationInfo": ci, "name": f"AIBOM-N {model['name']}",
           "rootElement": [model_id], "element": [d["spdxId"] for d in g if "spdxId" in d],
           # "extension" is left out: in the 3.0.1 JSON-LD context that word is also a property name, so the
           # value does not resolve to the profile identifier (SHACL rejects it)
           "profileConformance": ["core", "software", "ai", "simpleLicensing"]}
    g.append(doc)
    return {"@context": SPDX_CONTEXT, "@graph": g}
