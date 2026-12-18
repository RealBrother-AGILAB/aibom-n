"""RKR1: Rekor entry verification on two saved public entries (offline), and the submit guard."""
import base64
import copy
import json
from pathlib import Path

import pytest

from aibom_n import rekor

D = Path(__file__).parent / "data"
PUB = (D / "rekor_pub.pem").read_bytes()
ENTRIES = json.loads((D / "rekor_entries.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("uuid", list(ENTRIES))
def test_saved_public_entries_verify(uuid):
    r = rekor.verify_entry(uuid, ENTRIES[uuid], PUB)
    assert r["ok"], r["errors"]


@pytest.mark.parametrize("uuid", list(ENTRIES))
def test_tampered_entries_fail(uuid):
    e = ENTRIES[uuid]
    t1 = copy.deepcopy(e)
    t1["integratedTime"] += 1
    t2 = copy.deepcopy(e)
    b = bytearray(base64.b64decode(t2["body"]))
    b[5] ^= 1
    t2["body"] = base64.b64encode(bytes(b)).decode()
    t3 = copy.deepcopy(e)
    h = t3["verification"]["inclusionProof"]["hashes"]
    h[0] = ("0" if h[0][0] != "0" else "1") + h[0][1:]
    for t in (t1, t2, t3):
        assert not rekor.verify_entry(uuid, t, PUB)["ok"]


def test_submit_needs_confirmation(tmp_path):
    with pytest.raises(PermissionError):
        rekor.submit(tmp_path, tmp_path / "k.pem")


def test_staging_package_entry_offline(tmp_path):
    """RKR1 R-3: the DSSE entry made on Rekor staging for a signed test package, checked offline."""
    import shutil
    pub = (D / "rekor_staging_pub.pem").read_bytes()
    pkg = tmp_path / "pkg"
    shutil.copytree(D / "rekor_staging_pkg", pkg)
    assert rekor.verify_package(pkg, pub)["ok"]
    m = json.loads((pkg / "manifest.json").read_text(encoding="utf-8"))
    m["model"]["license"] = "other"
    (pkg / "manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    r = rekor.verify_package(pkg, pub)
    assert not r["ok"] and "Rekor entry is for another manifest" in r["errors"]
    assert not rekor.verify_package(D / "rekor_staging_pkg", PUB)["ok"]      # wrong log key


def test_pae_matches_dsse_spec():
    assert rekor.pae("t", b"hello") == b"DSSEv1 1 t 5 hello"
