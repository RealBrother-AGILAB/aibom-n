"""dev20 (BRG1): G7 items in the CycloneDX export, SPDX 3.0.1 export, OpenSSF model-signing bridge (oms-check)."""
import base64
import hashlib
import json
import re
from pathlib import Path

import pytest

from aibom_n import ops
from aibom_n.oms import oms_check, read_bundle
from aibom_n.report import cyclonedx, model_meta, spdx3

from conftest import tiny_llama

DOC = Path(__file__).resolve().parent.parent / "docs" / "taxonomy" / "aibom-n.md"
NAME = "acme-lab/tiny-model@0123abcd45"


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture
def made(tmp_path, key):
    k, pub = key
    d = tmp_path / "m"
    tiny_llama(bias=False).save(d)
    ops.mint(d, tmp_path / "p", name=NAME, license="apache-2.0", key_path=k, model_released="2024-11-01")
    return d, tmp_path / "p", pub


def _bundle(model_dir, out, skip=(), override=None):
    """An OMS-shaped signature file (statement only; the signature itself is model-signing's business)."""
    res = []
    for f in sorted(Path(model_dir).rglob("*")):
        rel = f.relative_to(model_dir).as_posix()
        if f.is_file() and rel not in skip:
            res.append({"name": rel, "algorithm": "sha256", "digest": (override or {}).get(rel, _sha(f))})
    st = {"_type": "https://in-toto.io/Statement/v1", "subject": [{"name": "m", "digest": {"sha256": "0" * 64}}],
          "predicateType": "https://model_signing/signature/v1.0", "predicate": {"resources": res}}
    env = {"payload": base64.b64encode(json.dumps(st).encode()).decode(), "payloadType": "application/vnd.in-toto+json",
           "signatures": [{"sig": ""}]}
    Path(out).write_text(json.dumps({"mediaType": "application/vnd.dev.sigstore.bundle.v0.3+json",
                                     "dsseEnvelope": env}))
    return out


def test_mint_records_weight_files_and_release(made):
    d, pkg, _ = made
    m = json.loads((pkg / "manifest.json").read_text())
    assert m["model"]["files"] == {"model.safetensors": _sha(d / "model.safetensors")}
    assert m["model"]["released"] == "2024-11-01"


def test_bad_release_date_rejected(tmp_path, key):
    d = tmp_path / "m"
    tiny_llama(bias=False).save(d)
    with pytest.raises(ValueError):
        ops.mint(d, tmp_path / "p", key_path=key[0], model_released="last spring")


def test_model_meta_parses_names():
    assert model_meta({"model": {"name": "Qwen/Qwen2.5-1.5B-Instruct-GGUF@91cad51170:q4_k_m"}}) == {
        "name": "Qwen/Qwen2.5-1.5B-Instruct-GGUF@91cad51170:q4_k_m", "manufacturer": "Qwen",
        "version": "91cad51170:q4_k_m"}
    mm = model_meta({"model": {"name": "HuggingFaceTB/SmolLM2-135M@93efa2f097"}})
    assert mm["purl"] == "pkg:huggingface/HuggingFaceTB/SmolLM2-135M@93efa2f097"
    assert "manufacturer" not in model_meta({"model": {"name": "local-dir"}})


@pytest.mark.parametrize("ver", ["1.6", "1.7"])
def test_cyclonedx_g7_items(made, ver):
    d, pkg, _ = made
    bom = cyclonedx(pkg, spec_version=ver, base_url="https://example.org/ledgers/tiny.aibom/")
    c = bom["metadata"]["component"]
    assert c["manufacturer"] == {"name": "acme-lab"} and c["version"] == "0123abcd45"
    assert c["purl"] == "pkg:huggingface/acme-lab/tiny-model@0123abcd45"
    assert c["modelCard"]["modelParameters"]["architectureFamily"] == "llama"
    names = {p["name"]: p["value"] for p in c["properties"] + c["modelCard"]["properties"]}
    assert names["aibom-n:model:released"] == "2024-11-01" and int(names["aibom-n:n_params"]) > 0
    refs = {r["url"]: r for r in c["externalReferences"]}
    led = refs["https://example.org/ledgers/tiny.aibom/ledger.parquet"]
    assert led["type"] == "evidence" and led["hashes"][0]["content"] == _sha(pkg / "ledger.parquet")
    w = [x for x in c["components"] if x["bom-ref"] == "weights-model.safetensors"][0]
    assert w["hashes"][0]["content"] == _sha(d / "model.safetensors")
    doc = {m.group(1) for line in DOC.read_text().splitlines() if (m := re.match(r"^\| `(aibom-n:[^`]+)` \|", line))}
    emitted = set()

    def walk(x):
        if isinstance(x, dict):
            emitted.update(p["name"] for p in x.get("properties", []) or [])
            [walk(v) for v in x.values()]
        elif isinstance(x, list):
            [walk(v) for v in x]
    walk(bom)
    assert emitted <= doc, sorted(emitted - doc)
    pytest.importorskip("cyclonedx.validation.json")
    from cyclonedx.schema import SchemaVersion
    from cyclonedx.validation.json import JsonStrictValidator
    err = JsonStrictValidator(SchemaVersion.V1_6 if ver == "1.6" else SchemaVersion.V1_7).validate_str(json.dumps(bom))
    assert err is None, err


def test_cyclonedx_relative_refs_by_default(made):
    _, pkg, _ = made
    urls = {r["url"] for r in cyclonedx(pkg)["metadata"]["component"]["externalReferences"]}
    assert {"manifest.json", "ledger.parquet"} <= urls


def test_spdx3_structure(made):
    d, pkg, _ = made
    doc = spdx3(pkg)
    assert doc["@context"] == "https://spdx.org/rdf/3.0.1/spdx-context.jsonld"
    g = doc["@graph"]
    by_type = {}
    for e in g:
        by_type.setdefault(e["type"], []).append(e)
    ci = by_type["CreationInfo"][0]
    assert ci["specVersion"] == "3.0.1" and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", ci["created"])
    model = [e for e in by_type["ai_AIPackage"] if e["spdxId"].endswith("#model")][0]
    assert model["software_packageVersion"] == "0123abcd45" and model["releaseTime"] == "2024-11-01T00:00:00Z"
    assert model["verifiedUsing"][0]["hashValue"] == json.loads((pkg / "manifest.json").read_text())["model"]["origin_hash"]
    props = {p["extension_cdxPropName"] for p in model["extension"][0]["extension_cdxProperty"]}
    assert "aibom-n:ledger_sha256" in props and "aibom-n:n_params" in props
    rels = {r["relationshipType"]: r for r in by_type["Relationship"]}
    assert set(rels) >= {"hasEvidence", "contains", "hasDeclaredLicense"}
    ids = {e["spdxId"] for e in g if "spdxId" in e}
    for r in by_type["Relationship"]:
        assert r["from"] in ids and set(r["to"]) <= ids
    sd = by_type["SpdxDocument"][0]
    assert sd["rootElement"] == [model["spdxId"]] and set(sd["element"]) == ids - {sd["spdxId"]}
    lic = by_type["simplelicensing_LicenseExpression"][0]
    assert lic["simplelicensing_licenseExpression"] == "Apache-2.0"


def test_spdx3_derived_release_is_descendant(tmp_path, key):
    k, _ = key
    m = tiny_llama(bias=False)
    m.save(tmp_path / "m")
    ops.mint(tmp_path / "m", tmp_path / "M", name="acme-lab/tiny@aaaa1111bb", key_path=k)
    ops.mint(tmp_path / "m", tmp_path / "D", name="acme-lab/tiny-q@bbbb2222cc", key_path=k, derived_from=tmp_path / "M")
    g = spdx3(tmp_path / "D")["@graph"]
    rel = [e for e in g if e["type"] == "Relationship" and e["relationshipType"] == "descendantOf"][0]
    anc = [e for e in g if e.get("spdxId") in rel["to"]][0]
    assert anc["name"] == "acme-lab/tiny@aaaa1111bb" and "exact" in rel["comment"]


def test_oms_consistent_and_names_changed_file(made, tmp_path):
    d, pkg, pub = made
    sig = _bundle(d, tmp_path / "m.sig")
    assert read_bundle(sig)["resources"]["model.safetensors"][1] == _sha(d / "model.safetensors")
    r = oms_check(sig, pkg, pub, model_dir=d)
    assert r["verdict"] == "consistent" and not r["problems"], r["problems"]
    cfg = d / "config.json"
    cfg.write_text(cfg.read_text().replace("{", '{"note": "x", ', 1))
    r = oms_check(sig, pkg, pub, model_dir=d)
    assert r["verdict"] == "inconsistent" and r["problem_files"] == ["config.json"]


def test_oms_resigned_weights_named_without_disk(made, tmp_path):
    d, pkg, pub = made
    sig = _bundle(d, tmp_path / "m.sig", override={"model.safetensors": "f" * 64})
    r = oms_check(sig, pkg, pub)                      # ledger-only: per-file weight hash in the manifest
    assert r["verdict"] == "inconsistent" and r["problem_files"] == ["model.safetensors"]
    assert r["problems"][0]["issue"] == "signed digest differs from the ledger record"


def test_oms_unsigned_ledger_file(made, tmp_path):
    d, pkg, pub = made
    sig = _bundle(d, tmp_path / "m.sig", skip=("config.json",))
    r = oms_check(sig, pkg, pub, model_dir=d)
    assert r["problem_files"] == ["config.json"] and "not signed" in r["problems"][0]["issue"]


def test_oms_rejects_other_statements(tmp_path):
    st = {"_type": "https://in-toto.io/Statement/v1", "predicateType": "https://slsa.dev/provenance/v1", "predicate": {}}
    env = {"payload": base64.b64encode(json.dumps(st).encode()).decode(), "payloadType": "application/vnd.in-toto+json"}
    (tmp_path / "x.sig").write_text(json.dumps({"dsseEnvelope": env}))
    with pytest.raises(ValueError):
        read_bundle(tmp_path / "x.sig")


def test_oms_real_signature_if_available(made, tmp_path):
    pytest.importorskip("model_signing")
    try:
        from model_signing import signing
    except ImportError as e:  # pragma: no cover
        pytest.skip(f"model-signing unusable here: {e}")
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    d, pkg, pub = made
    k = ec.generate_private_key(ec.SECP256R1())
    (tmp_path / "k.pem").write_bytes(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                                     serialization.NoEncryption()))
    (tmp_path / "k.pub").write_bytes(k.public_key().public_bytes(serialization.Encoding.PEM,
                                                                 serialization.PublicFormat.SubjectPublicKeyInfo))
    signing.Config().use_elliptic_key_signer(private_key=str(tmp_path / "k.pem")).sign(str(d), str(tmp_path / "s.sig"))
    r = oms_check(tmp_path / "s.sig", pkg, pub, model_dir=d, oms_public_key=tmp_path / "k.pub")
    assert r["oms_signature"]["valid"] and r["verdict"] == "consistent"
