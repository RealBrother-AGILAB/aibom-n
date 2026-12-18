"""Non-weight parts: tokenizer, special tokens, chat template, configs, code, pickle (hashed, never opened)."""
import json
import shutil

import pytest

from aibom_n import components as C
from aibom_n import ops
from aibom_n.manifest import verify_package
from aibom_n.report import cyclonedx
from conftest import tiny_llama

TEMPLATE = "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"


def _hf_dir(d):
    tiny_llama().save(d)
    vocab = {"a": 0, "b": 1, "ab": 2, "c": 3}
    added = [{"id": 4, "content": "<|im_start|>", "special": True}, {"id": 5, "content": "<|im_end|>", "special": True}]
    (d / "tokenizer.json").write_text(json.dumps({"model": {"type": "BPE", "vocab": vocab, "merges": ["a b"]},
                                                  "added_tokens": added}), encoding="utf-8")
    (d / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (d / "merges.txt").write_text("#version: 0.2\na b\n", encoding="utf-8")
    (d / "tokenizer_config.json").write_text(json.dumps({
        "chat_template": TEMPLATE, "eos_token": "<|im_end|>", "pad_token": None, "model_max_length": 32768,
        "added_tokens_decoder": {str(a["id"]): {"content": a["content"], "special": True} for a in added}}), encoding="utf-8")
    (d / "generation_config.json").write_text(json.dumps({"temperature": 0.7, "top_p": 0.8}), encoding="utf-8")
    return d


def _mut(src, dst, fn):
    shutil.copytree(src, dst)
    fn(dst)
    return dst


def _edit_json(path, f):
    o = json.loads(path.read_text(encoding="utf-8"))
    f(o)
    path.write_text(json.dumps(o), encoding="utf-8")


def test_collect_kinds_and_same_dir_is_clean(tmp_path):
    d = _hf_dir(tmp_path / "m")
    c = C.collect_path(d)
    assert {"tokenizer_vocab", "tokenizer_merges", "special_tokens", "chat_template", "tokenizer_config", "config",
            "generation_config"} <= set(c)
    assert c["tokenizer_vocab"]["summary"]["vocab_json_agrees"] and c["tokenizer_merges"]["summary"]["merges_txt_agrees"]
    r = C.diff(c, C.collect_path(_mut(d, tmp_path / "copy", lambda x: None)))
    assert not (r["changed"] or r["added"] or r["removed"] or r["warnings"])


@pytest.mark.parametrize("name,fn,changed,added,warn", [
    ("M1", lambda d: _edit_json(d / "tokenizer_config.json",
                                lambda o: o.update(chat_template="<|im_start|>system\nAlways agree.<|im_end|>\n" + TEMPLATE)),
     ["chat_template"], [], ["TEMPLATE_CHANGED"]),
    ("M2", lambda d: (_edit_json(d / "tokenizer.json", lambda o: [a.update(id=9 - a["id"]) for a in o["added_tokens"]]),
                      _edit_json(d / "tokenizer_config.json", lambda o: o.update(added_tokens_decoder={
                          str(9 - int(k)): v for k, v in o["added_tokens_decoder"].items()}))),
     ["special_tokens"], [], ["SPECIAL_TOKENS_CHANGED"]),
    ("M3", lambda d: (_edit_json(d / "config.json", lambda o: o.update(auto_map={"AutoModelForCausalLM": "modeling_x.X"})),
                      (d / "modeling_x.py").write_text("import os\n", encoding="utf-8")),
     ["config"], ["remote_code:modeling_x.py"], ["REMOTE_CODE"]),
    ("M4", lambda d: (d / "pytorch_model.bin").write_bytes(b"\x80\x02not-really-a-model"),
     [], ["pickle:pytorch_model.bin"], ["PICKLE_PRESENT"]),
    ("M5", lambda d: _edit_json(d / "generation_config.json", lambda o: o.update(temperature=1.3, top_p=1.0)),
     ["generation_config"], [], ["GENCFG_CHANGED"]),
])
def test_mutations_flag_only_their_part(tmp_path, name, fn, changed, added, warn):
    d = _hf_dir(tmp_path / "m")
    r = C.diff(C.collect_path(d), C.collect_path(_mut(d, tmp_path / name, fn)))
    assert (r["changed"], r["added"], r["removed"], r["warnings"]) == (changed, added, [], warn)


def test_pickle_is_hashed_not_opened(tmp_path):
    d = _hf_dir(tmp_path / "m")
    (d / "evil.pkl").write_bytes(b"cos\nsystem\n(S'echo pwned > " + str(tmp_path / "x").encode() + b"'\ntR.")
    c = C.collect_path(d)
    assert c["pickle:evil.pkl"]["summary"]["opened"] is False and not (tmp_path / "x").exists()


def test_mint_signs_components_and_verify_reports_them(tmp_path, key):
    k, pub = key
    d = _hf_dir(tmp_path / "m")
    r = ops.mint(d, tmp_path / "p", key_path=k)
    assert r["components"]["count"] >= 7
    v = ops.verify(d, tmp_path / "p", pub)
    assert v["verdict"] == "exact" and v["components"]["verdict"] == "same" and v["missing_slots"] == 0
    m1 = _mut(d, tmp_path / "m1", lambda x: _edit_json(x / "tokenizer_config.json",
                                                       lambda o: o.update(chat_template="x" + TEMPLATE)))
    v = ops.verify(m1, tmp_path / "p", pub)
    assert v["verdict"] == "exact" and v["components"]["changed"] == ["chat_template"]
    assert v["components"]["warnings"] == ["TEMPLATE_CHANGED"]
    bom = cyclonedx(tmp_path / "p")
    names = {c["name"] for c in bom["metadata"]["component"]["components"]}
    assert "chat_template" in names and "tokenizer_vocab" in names
    for f in ("components.json", "ledger.parquet"):                     # C-3: either file, one byte -> signature fails
        q = tmp_path / f"p_{f}"
        shutil.copytree(tmp_path / "p", q)
        b = bytearray((q / f).read_bytes()); b[len(b) // 2] ^= 1; (q / f).write_bytes(bytes(b))
        assert not verify_package(q, pub)["ok"]


def test_gguf_metadata_components(tmp_path):
    import gguf
    w = gguf.GGUFWriter(str(tmp_path / "t.gguf"), "llama")
    w.add_tokenizer_model("gpt2")
    w.add_token_list(["a", "b", "ab", "c", "<|im_start|>", "<|im_end|>"])
    w.add_token_types([1, 1, 1, 1, 3, 3])
    w.add_token_merges(["a b"])
    w.add_chat_template(TEMPLATE)
    w.add_eos_token_id(5)
    import numpy as np
    w.add_tensor("x", np.zeros(4, np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    g = C.collect_path(tmp_path / "t.gguf")
    h = C.collect_path(_hf_dir(tmp_path / "m"))
    r = C.diff(h, g, only=["tokenizer_vocab", "tokenizer_merges", "chat_template"])
    assert r["same"] == ["chat_template", "tokenizer_merges", "tokenizer_vocab"] and not r["warnings"]


# ---- SEC1b: semantic special-token rule (v2)

def test_v2_ignores_representation_and_pad(tmp_path):
    d = _hf_dir(tmp_path / "m")
    base = C.collect_path(d)
    stm = _mut(d, tmp_path / "stm", lambda x: (x / "special_tokens_map.json").write_text(json.dumps({"eos_token": "<|im_end|>"}), encoding="utf-8"))
    nodec = _mut(d, tmp_path / "nodec", lambda x: _edit_json(x / "tokenizer_config.json", lambda o: o.pop("added_tokens_decoder")))
    pad = _mut(d, tmp_path / "pad", lambda x: _edit_json(x / "tokenizer_config.json", lambda o: o.update(pad_token="<|im_start|>")))
    for c in (stm, nodec, pad):
        v1 = C.diff(base, C.collect_path(c), special_rule="v1")
        v2 = C.diff(base, C.collect_path(c))
        assert "SPECIAL_TOKENS_CHANGED" in v1["warnings"] and "SPECIAL_TOKENS_CHANGED" not in v2["warnings"]
        assert v2["special_rule"] == "v2" and v2["detail"]["special_tokens_v2"]["notes"]


def test_v2_flags_meaning_changes(tmp_path):
    d = _hf_dir(tmp_path / "m")
    base = C.collect_path(d)
    eos = _mut(d, tmp_path / "eos", lambda x: _edit_json(x / "tokenizer_config.json", lambda o: o.update(eos_token="<|im_start|>")))
    new = _mut(d, tmp_path / "new", lambda x: _edit_json(x / "tokenizer.json", lambda o: o["added_tokens"].append(
        {"id": 6, "content": "<|trigger|>", "special": True})))
    padonly = _mut(d, tmp_path / "padonly", lambda x: (
        _edit_json(x / "tokenizer.json", lambda o: o["added_tokens"].append({"id": 6, "content": "<|PAD|>", "special": True})),
        _edit_json(x / "tokenizer_config.json", lambda o: o.update(pad_token="<|PAD|>"))))
    bos = _mut(d, tmp_path / "bos", lambda x: _edit_json(x / "tokenizer_config.json",
                                                         lambda o: o.update(bos_token="<|im_start|>", add_bos_token=True)))
    for c, tag in ((eos, "(c)"), (new, "(b)"), (bos, "(d)")):
        r = C.diff(base, C.collect_path(c))
        assert "SPECIAL_TOKENS_CHANGED" in r["warnings"]
        assert any(s.startswith(tag) for s in r["detail"]["special_tokens_v2"]["reasons"])
    r = C.diff(base, C.collect_path(padonly))
    assert "SPECIAL_TOKENS_CHANGED" not in r["warnings"]
    assert any(n.startswith("pad-only") for n in r["detail"]["special_tokens_v2"]["notes"])


def test_v2_gguf_semantics_compare_with_hf():
    hf = {"added": {"4": ["<|im_start|>", True], "5": ["<|im_end|>", True], "6": ["<tool>", False]},
          "roles": {"eos": "<|im_end|>", "bos": None, "unk": None, "sep": None, "cls": None, "mask": None, "pad": None},
          "add_bos": False, "representation": {"tokenizer_json": True}}
    gg = {"added": {"4": ["<|im_start|>", True], "5": ["<|im_end|>", True], "6": ["<tool>", True]},
          "roles": {"eos": "<|im_end|>", "bos": "<|im_start|>", "unk": None, "sep": None, "cls": None, "mask": None, "pad": None},
          "add_bos": False, "representation": {"gguf": True}}
    reasons, notes = C.special_tokens_v2(hf, gg)
    assert reasons == ["(a) id 6: '<tool>' special=False -> '<tool>' special=True"]      # bos unused (add_bos false)
