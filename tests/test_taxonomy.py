"""dev16 (STD1): CycloneDX export property names follow docs/taxonomy/aibom-n.md and the taxonomy naming rules,
and exports validate against the official 1.6 and 1.7 JSON schemas."""
import json
import re
from pathlib import Path

import pytest

from aibom_n import ops
from aibom_n.report import cyclonedx
from test_canonical import _master, _tied

DOC = Path(__file__).resolve().parent.parent / "docs" / "taxonomy" / "aibom-n.md"
NAME_RE = re.compile(r"^aibom-n(:[A-Za-z0-9_\- ]+)+$")


def _doc_names():
    return {m.group(1) for line in DOC.read_text().splitlines()
            if (m := re.match(r"^\| `(aibom-n:[^`]+)` \|", line))}


def _names(x, acc):
    if isinstance(x, dict):
        acc.update(p["name"] for p in x.get("properties", []) or [] if p["name"].startswith("aibom-n:"))
        for v in x.values():
            _names(v, acc)
    elif isinstance(x, list):
        for v in x:
            _names(v, acc)
    return acc


def test_doc_names_follow_taxonomy_rules():
    names = _doc_names()
    assert len(names) >= 20
    assert all(NAME_RE.match(n) for n in names), [n for n in names if not NAME_RE.match(n)]


@pytest.fixture
def pkgs(key, tmp_path):
    k, _ = key
    m = _tied(_master())
    d = tmp_path / "m"
    m.save(d)
    ops.mint(d, tmp_path / "M.aibom", key_path=k, license="apache-2.0")
    return tmp_path / "M.aibom"


@pytest.mark.parametrize("ver", ["1.6", "1.7"])
def test_export_names_documented_and_schema_valid(pkgs, ver):
    bom = cyclonedx(pkgs, spec_version=ver)
    assert bom["specVersion"] == ver and bom["$schema"].endswith(f"bom-{ver}.schema.json")
    emitted = _names(bom, set())
    assert emitted and emitted <= _doc_names(), sorted(emitted - _doc_names())
    assert "aibom-n:slots:total" in emitted and not any(n.startswith("aibom-n:slots.") for n in emitted)
    assert bom["metadata"]["component"]["licenses"] == [{"license": {"id": "Apache-2.0"}}]
    pytest.importorskip("cyclonedx.validation.json")
    from cyclonedx.schema import SchemaVersion
    from cyclonedx.validation.json import JsonStrictValidator
    err = JsonStrictValidator(SchemaVersion.V1_6 if ver == "1.6" else SchemaVersion.V1_7).validate_str(json.dumps(bom))
    assert err is None, err


def test_unknown_spec_version_rejected(pkgs):
    with pytest.raises(ValueError):
        cyclonedx(pkgs, spec_version="1.5")
