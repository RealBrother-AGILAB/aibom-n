"""dev17: re-signing packages with a new key, key-rotation statements, passphrase-protected keys."""
import json

import pytest

from aibom_n import ops
from aibom_n.manifest import generate_key, load_key, read_manifest, verify_package
from aibom_n.resign import ResignError, resign, rotation_cosign, rotation_statement, rotation_verify
from test_canonical import _master, _tied


@pytest.fixture
def two_keys(tmp_path):
    old = tmp_path / "old.pem"
    new = tmp_path / "new.pem"
    return (old, generate_key(old)), (new, generate_key(new, b"correct horse battery"))


@pytest.fixture
def master_and_derived(two_keys, tmp_path):
    (old, _), _ = two_keys
    m = _tied(_master())
    d = tmp_path / "m"
    m.save(d)
    ops.mint(d, tmp_path / "M.aibom", key_path=old)
    ops.mint(d, tmp_path / "D.aibom", key_path=old, derived_from=tmp_path / "M.aibom")
    return d, tmp_path / "M.aibom", tmp_path / "D.aibom"


def test_encrypted_key_needs_passphrase(two_keys, monkeypatch):
    _, (new, pub) = two_keys
    assert b"ENCRYPTED" in new.read_bytes()
    monkeypatch.setenv("AIBOM_N_KEY_PASSPHRASE", "correct horse battery")
    from aibom_n.manifest import public_hex
    assert public_hex(load_key(new)) == pub
    with pytest.raises(ValueError):
        load_key(new, b"wrong passphrase")


def test_resign_keeps_ledger_and_verifies(two_keys, master_and_derived, tmp_path):
    (_, old_pub), (new, new_pub) = two_keys
    model, M, D = master_and_derived
    key = load_key(new, b"correct horse battery")
    r = resign(M, tmp_path / "M2.aibom", key, expect_old_pubkey=old_pub)
    assert r["old_pubkey"] == old_pub and r["new_pubkey"] == new_pub
    assert (tmp_path / "M2.aibom" / "ledger.parquet").read_bytes() == (M / "ledger.parquet").read_bytes()
    m2 = read_manifest(tmp_path / "M2.aibom")
    assert m2["resigned"]["previous_pubkey"] == old_pub and m2["tool"] == read_manifest(M)["tool"]
    assert verify_package(tmp_path / "M2.aibom", new_pub)["ok"]
    assert verify_package(tmp_path / "M2.aibom", old_pub)["trusted_key"] is False
    assert verify_package(M, old_pub)["ok"]                                   # source untouched
    v = ops.verify(model, tmp_path / "M2.aibom", new_pub)
    assert v["verdict"] == "exact"
    d2 = resign(D, tmp_path / "D2.aibom", key)
    dm = read_manifest(tmp_path / "D2.aibom")["derived_from"]
    assert dm["master_publisher_pubkey"] == new_pub and dm["master_publisher_pubkey_previous"] == old_pub
    assert d2["new_manifest_sha256"] != d2["old_manifest_sha256"]


def test_resign_refuses_tampered_or_wrong_key(two_keys, master_and_derived, tmp_path):
    (_, old_pub), (new, _) = two_keys
    _, M, _ = master_and_derived
    key = load_key(new, b"correct horse battery")
    with pytest.raises(ResignError):
        resign(M, tmp_path / "x.aibom", key, expect_old_pubkey="00" * 32)
    (M / "components.json").write_text((M / "components.json").read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ResignError):
        resign(M, tmp_path / "y.aibom", key)
    assert not (tmp_path / "y.aibom").exists()


def test_resign_drops_old_inclusion_proof(two_keys, master_and_derived, tmp_path):
    (old, _), (new, _) = two_keys
    _, M, _ = master_and_derived
    (M / "transparency.json").write_text("{}", encoding="utf-8")
    resign(M, tmp_path / "M3.aibom", load_key(new, b"correct horse battery"))
    assert not (tmp_path / "M3.aibom" / "transparency.json").exists()


def test_rotation_statement_needs_both_keys(two_keys, master_and_derived, tmp_path):
    (old, old_pub), (new, _) = two_keys
    _, M, _ = master_and_derived
    nk = load_key(new, b"correct horse battery")
    r = resign(M, tmp_path / "M4.aibom", nk)
    st = rotation_statement(old_pub, nk, [{"id": "M", **r}])
    assert rotation_verify(st)["ok"] is False and rotation_verify(st)["new_signature_valid"]
    with pytest.raises(ResignError):
        rotation_cosign(st, nk)
    st2 = rotation_cosign(st, load_key(old))
    assert rotation_verify(st2)["ok"] and rotation_verify(st2)["packages"] == 1
    st2["packages"][0]["new_manifest_sha256"] = "0" * 64
    assert rotation_verify(st2)["ok"] is False
    json.dumps(st2)


def test_log_issuer_change_explained_by_rotation(two_keys, master_and_derived, tmp_path):
    from aibom_n import translog
    (old, old_pub), (new, _) = two_keys
    _, M, _ = master_and_derived
    logk = tmp_path / "log.pem"
    log_pub = generate_key(logk)
    log = tmp_path / "log"
    translog.append(log, M, logk)
    nk = load_key(new, b"correct horse battery")
    r = resign(M, tmp_path / "M5.aibom", nk)
    translog.append(log, tmp_path / "M5.aibom", logk)
    v = translog.verify(tmp_path / "M5.aibom", log_pub, log)
    assert v["ok"] and v["issuer_conflict"] and "issuer_conflict_explained" not in v
    st = rotation_cosign(rotation_statement(old_pub, nk, [{"id": "M", **r}]), load_key(old))
    assert translog.verify(tmp_path / "M5.aibom", log_pub, log, rotations=[st])["issuer_conflict_explained"]
    half = rotation_statement(old_pub, nk, [{"id": "M", **r}])          # new key only: not enough
    assert not translog.verify(tmp_path / "M5.aibom", log_pub, log, rotations=[half])["issuer_conflict_explained"]
