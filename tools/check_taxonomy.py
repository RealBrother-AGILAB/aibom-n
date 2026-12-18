"""STD-2 check: CycloneDX exports validate against the official JSON schemas and every `aibom-n:` property name
appears, exactly, in docs/taxonomy/aibom-n.md and follows the taxonomy naming rules.

usage: python3 tools/check_taxonomy.py <package.aibom> [...]   (exit 0 when everything passes)"""
import json
import re
import sys
from pathlib import Path

from cyclonedx.schema import SchemaVersion
from cyclonedx.validation.json import JsonStrictValidator

from aibom_n.report import cyclonedx

DOC = Path(__file__).resolve().parent.parent / "docs" / "taxonomy" / "aibom-n.md"
NAME_RE = re.compile(r"^aibom-n(:[A-Za-z0-9_\- ]+)+$")    # segments: ASCII alnum, "-", "_", " "; ":" separates


def doc_names() -> set[str]:
    out = set()
    for line in DOC.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\| `(aibom-n:[^`]+)` \|", line)
        if m:
            out.add(m.group(1))
    return out


def walk_props(x, acc):
    if isinstance(x, dict):
        for p in x.get("properties", []) or []:
            if p.get("name", "").startswith("aibom-n:"):
                acc.add(p["name"])
        for v in x.values():
            walk_props(v, acc)
    elif isinstance(x, list):
        for v in x:
            walk_props(v, acc)


def main(pkgs):
    names = doc_names()
    bad_doc = sorted(n for n in names if not NAME_RE.match(n))
    ok = not bad_doc
    seen = set()
    report = {"doc_names": len(names), "doc_names_breaking_rules": bad_doc, "packages": {}}
    for pkg in pkgs:
        r = {}
        for ver, sv in (("1.6", SchemaVersion.V1_6), ("1.7", SchemaVersion.V1_7)):
            bom = cyclonedx(pkg, spec_version=ver)
            err = JsonStrictValidator(sv).validate_str(json.dumps(bom))
            r[f"schema_{ver}"] = "ok" if err is None else str(err)[:300]
            ok &= err is None
            emitted = set()
            walk_props(bom, emitted)
            seen |= emitted
            missing = sorted(emitted - names)
            r[f"not_in_doc_{ver}"] = missing
            ok &= not missing
        report["packages"][Path(pkg).name] = r
    report["emitted_names"] = len(seen)
    report["doc_names_not_emitted_here"] = sorted(names - seen)
    report["pass"] = bool(ok)
    print(json.dumps(report, indent=1, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
