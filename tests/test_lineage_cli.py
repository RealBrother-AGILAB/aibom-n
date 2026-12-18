import json

import pytest
import yaml

from aibom_n.cli import main
from aibom_n.mergekit import from_mergekit, parse
from aibom_n.report import cyclonedx, lineage


def test_parse_passthrough_exact():
    cfg = {"merge_method": "passthrough", "slices": [
        {"sources": [{"model": "A", "layer_range": [0, 4]}]},
        {"sources": [{"model": "B", "layer_range": [2, 6]}]}]}
    lin = parse(cfg)
    assert lin["attribution"] == "exact"
    assert [L["sources"][0]["model"] for L in lin["layers"]] == ["A"] * 4 + ["B"] * 4
    assert lin["layers"][4]["sources"][0]["layer"] == 2


def test_parse_slerp_gradient_and_ties():
    cfg = {"merge_method": "slerp", "base_model": "A", "slices": [{"sources": [
        {"model": "A", "layer_range": [0, 5]}, {"model": "B", "layer_range": [0, 5], "parameters": {"t": [0, 1]}}]}]}
    lin = parse(cfg)
    b_weights = [next(s["weight"] for s in L["sources"] if s["model"] == "B") for L in lin["layers"]]
    assert b_weights == pytest.approx([0, 0.25, 0.5, 0.75, 1.0])
    ties = {"merge_method": "ties", "base_model": "base", "models": [
        {"model": "x", "parameters": {"weight": 1.0, "density": 0.5}},
        {"model": "y", "parameters": {"weight": [{"filter": "mlp", "value": 0.2}, {"value": 0.5}], "density": 1}}]}
    lin = parse(ties, num_layers=2)
    w = {s["model"]: s["weight"] for s in lin["layers"][0]["sources"]}
    assert w == pytest.approx({"base": 0.5, "x": 0.25, "y": 0.25})
    with pytest.raises(ValueError):
        parse({"merge_method": "linear", "models": [{"model": "x"}]})   # no layer count


def test_from_mergekit_layer_level_and_cyclonedx(tmp_path):
    cfg = {"merge_method": "passthrough", "slices": [
        {"sources": [{"model": "org/A", "layer_range": [0, 3]}]},
        {"sources": [{"model": "org/B", "layer_range": [0, 1]}]}]}
    (tmp_path / "m.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    r = from_mergekit(tmp_path / "m.yaml", tmp_path / "pkg", licenses={"org/A": "Apache-2.0", "org/B": "llama3"})
    assert r["ledger_level"] == "layer" and r["lineage_share"] == {"org/A": 0.75, "org/B": 0.25}
    lin = lineage(tmp_path / "pkg")
    assert {o["name"]: o["slot_share"] for o in lin["by_origin"]} == {"org/A": 0.75, "org/B": 0.25}
    bom = cyclonedx(tmp_path / "pkg")
    anc = bom["metadata"]["component"]["pedigree"]["ancestors"]
    assert {a["name"] for a in anc} == {"org/A", "org/B"}
    lic = {a["name"]: a["licenses"][0]["license"] for a in anc}
    assert lic["org/A"] == {"id": "Apache-2.0"} and lic["org/B"] == {"name": "llama3"}
    try:
        from cyclonedx.schema import SchemaVersion
        from cyclonedx.validation.json import JsonStrictValidator
    except ImportError:
        pytest.skip("cyclonedx-python-lib not installed")
    assert JsonStrictValidator(SchemaVersion.V1_6).validate_str(json.dumps(bom)) is None


def test_cli_end_to_end(llama_dir, tmp_path, capsys):
    k = tmp_path / "k.pem"
    main(["keygen", str(k)])
    pub = capsys.readouterr().out.strip().split()[-1]
    pkg = tmp_path / "pkg"
    main(["mint", str(llama_dir), "--out", str(pkg), "--key", str(k), "--license", "Apache-2.0"])
    assert "signed    yes" in capsys.readouterr().out
    main(["verify", str(llama_dir), str(pkg), "--pubkey", pub, "--strict"])
    assert "verdict   EXACT" in capsys.readouterr().out
    main(["diff", str(llama_dir), str(llama_dir)])
    assert "IDENTICAL" in capsys.readouterr().out
    main(["export", str(pkg), "-o", str(tmp_path / "bom.json")])
    assert json.loads((tmp_path / "bom.json").read_text(encoding="utf-8"))["specVersion"] == "1.6"
    main(["audit", str(pkg), "--model", str(llama_dir), "--pubkey", pub])
    out = capsys.readouterr().out
    assert "Tier 1  package OK" in out and "Tier 2  exact" in out
    from aibom_n.slots import pack
    main(["inspect", str(pkg), "--slot", str(pack(1, 0, 0xFFFF, 5))])
    row = json.loads(capsys.readouterr().out)
    assert row["slot"] == "ffn/L0/B-/U5"
    main(["inspect", str(pkg), "--slot", row["uri"]])
    assert json.loads(capsys.readouterr().out)["uid"] == row["uid"]
