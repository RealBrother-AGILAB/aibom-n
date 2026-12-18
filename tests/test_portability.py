"""dev23: the package behaves the same whatever the platform's code page, line ends or preinstalled libraries."""
import ast
import io
import re
import sys
from pathlib import Path

from aibom_n import cli
from aibom_n import components as C
from test_components import _hf_dir

ROOT = Path(__file__).resolve().parents[1]
SOURCES = sorted((ROOT / "aibom_n").rglob("*.py"))
DIST = {"yaml": "pyyaml"}                     # import name -> distribution name
OPTIONAL = {"model_signing", "torch"}         # imported only by the calls that need them


def _calls(tree):
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            attr = isinstance(n.func, ast.Attribute)
            yield n, n.func.attr if attr else getattr(n.func, "id", ""), attr


def test_text_files_name_their_encoding_and_line_ends():
    bad = []
    for p in SOURCES:
        for n, name, attr in _calls(ast.parse(p.read_bytes())):
            mode = next((a.value for a in n.args[1:2] if isinstance(a, ast.Constant)), "r")
            text_open = name == "open" and not attr and "b" not in str(mode)
            if name not in ("read_text", "write_text") and not text_open:
                continue
            kw = {k.arg for k in n.keywords}
            writes = name == "write_text" or (text_open and set(str(mode)) & set("wax"))
            if "encoding" not in kw or (writes and "newline" not in kw):
                bad.append(f"{p.name}:{n.lineno} {name}")
    assert not bad


def test_every_third_party_import_is_a_declared_dependency():
    block = re.search(r"^dependencies = \[(.*?)\]", (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M | re.S).group(1)
    declared = {re.split(r"[<>=]", d)[0].lower() for d in re.findall(r'"([^"]+)"', block)}
    used = set()
    for p in SOURCES:
        for n in ast.walk(ast.parse(p.read_bytes())):
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else \
                [n.module] if isinstance(n, ast.ImportFrom) and not n.level else []
            used |= {m.split(".")[0] for m in mods}
    used -= set(sys.stdlib_module_names) | OPTIONAL | {"aibom_n"}
    assert {DIST.get(m, m).lower() for m in used} <= declared


def test_merges_txt_with_crlf_agrees(tmp_path):
    d = _hf_dir(tmp_path / "m")
    for data, agrees in ((b"#version: 0.2\r\na b\r\n", True), (b"#version: 0.2\na b\n", True), (b"#version: 0.2\r\na c\r\n", False)):
        (d / "merges.txt").write_bytes(data)
        assert C.collect_path(d)["tokenizer_merges"]["summary"]["merges_txt_agrees"] is agrees


def test_console_without_the_character_escapes_it(monkeypatch):
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp949"))
    cli._safe_console()
    print("head \u2014 tie")
    sys.stdout.flush()
    assert raw.getvalue().split(b"\n")[0].rstrip() == b"head \\u2014 tie"
