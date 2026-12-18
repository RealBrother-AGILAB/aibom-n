"""Non-weight parts of a model release: tokenizer, special tokens, chat template, configs, code, pickle files.

Weight fingerprints cannot see the parts that change behaviour without touching a weight: a chat template that
adds a system line, a special token moved to another id, `auto_map` pointing at repository code, a weight file
swapped for a pickle. Each such part is recorded as a component (unit type 0x8, block = kind, unit_idx = index
within the kind) with a canonical hash, and the detail goes to `components.json`, signed with the package.

Safety: pickle and code files are only hashed as bytes. Nothing here unpickles, imports or runs them.
"""
from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path

import numpy as np

COMPONENTS_FILE = "components.json"
SPEC = "aibom-n components 0.2"
KINDS = {"tokenizer_vocab": 1, "tokenizer_merges": 2, "special_tokens": 3, "chat_template": 4,
         "tokenizer_config": 5, "config": 6, "generation_config": 7, "remote_code": 8, "pickle": 9, "executable": 10}
PICKLE_EXT = (".bin", ".pt", ".pth", ".pkl", ".pickle", ".ckpt", ".joblib")
EXEC_EXT = (".so", ".dylib", ".dll", ".exe", ".sh", ".ipynb")
ROLE_KEYS = ("bos_token", "eos_token", "pad_token", "unk_token", "sep_token", "cls_token", "mask_token",
             "additional_special_tokens")
# provenance fields written by the saving library, not by the model author: left out of the canonical hash
# (SEC1 post-hoc: official AWQ/GPTQ re-uploads differ from the master only in transformers_version)
PROVENANCE_KEYS = ("transformers_version", "_from_model_config", "_name_or_path", "_commit_hash")
SEM_ROLES = ("eos", "bos", "unk", "sep", "cls", "mask", "pad")
WARN_ROLES = ("eos", "unk", "sep", "cls", "mask")      # SEC1b: roles whose change alters what the model emits/reads
WARNINGS = ("TEMPLATE_CHANGED", "SPECIAL_TOKENS_CHANGED", "GENCFG_CHANGED", "REMOTE_CODE", "PICKLE_PRESENT",
            "EXECUTABLE_PRESENT")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def _content(v):
    return v.get("content") if isinstance(v, dict) else v


def _norm_template(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip()


# ---------------------------------------------------------------- sources

class DirSource:
    """Files of a model directory. Large files are hashed by streaming; nothing is parsed unless it is JSON/text."""

    def __init__(self, root):
        self.root = Path(root)

    def files(self) -> list[str]:
        return sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*")
                      if p.is_file() and not any(part.startswith(".") for part in p.relative_to(self.root).parts))

    def read(self, rel: str) -> bytes:
        return (self.root / rel).read_bytes()

    def sha256(self, rel: str) -> str:
        h = hashlib.sha256()
        with open(self.root / rel, "rb") as f:
            while b := f.read(1 << 24):
                h.update(b)
        return h.hexdigest()


class MapSource:
    """For remote listings: {path: bytes} for small files read, {path: sha256} for files only hashed (e.g. LFS)."""

    def __init__(self, data: dict[str, bytes], hashes: dict[str, str]):
        self.data, self.hashes = data, hashes

    def files(self):
        return sorted(set(self.data) | set(self.hashes))

    def read(self, rel):
        if rel not in self.data:
            raise KeyError(f"{rel} was not fetched")
        return self.data[rel]

    def sha256(self, rel):
        return self.hashes.get(rel) or _sha(self.data[rel])


# ---------------------------------------------------------------- collection

def _rec(kind, name, files, canon_hash, raw=None, summary=None):
    return {"key": kind if name is None else f"{kind}:{name}", "kind": kind, "files": files, "hash": canon_hash,
            "sha256_raw": raw, "summary": summary or {}}


def collect(src) -> dict[str, dict]:
    """{key: component record} for a directory-like source (HF layout)."""
    files = src.files()
    fs = set(files)
    out: dict[str, dict] = {}
    j = lambda rel: json.loads(src.read(rel).decode("utf-8")) if rel in fs else None
    tok, tcfg, cfg, gcfg, stm = (j(f) for f in ("tokenizer.json", "tokenizer_config.json", "config.json",
                                                "generation_config.json", "special_tokens_map.json"))
    # vocabulary and merges (model.vocab only: added tokens belong to special_tokens)
    vocab = merges = None
    src_v = src_m = None
    if tok and isinstance(tok.get("model"), dict):
        if isinstance(tok["model"].get("vocab"), dict):
            vocab, src_v = tok["model"]["vocab"], ["tokenizer.json"]
        if isinstance(tok["model"].get("merges"), list):
            merges, src_m = [m if isinstance(m, str) else " ".join(m) for m in tok["model"]["merges"]], ["tokenizer.json"]
    vj = j("vocab.json") if "vocab.json" in fs else None
    mt = None
    if "merges.txt" in fs:
        mt = [ln for ln in src.read("merges.txt").decode("utf-8").replace("\r\n", "\n").split("\n") if ln and not ln.startswith("#version")]
    if vocab is None and vj is not None:
        vocab, src_v = vj, ["vocab.json"]
    if merges is None and mt is not None:
        merges, src_m = mt, ["merges.txt"]
    if vocab is not None:
        pairs = sorted(([int(i), t] for t, i in vocab.items()), key=lambda p: p[0])
        out["tokenizer_vocab"] = _rec("tokenizer_vocab", None, src_v, _sha(_canon(pairs)),
                                      summary={"size": len(pairs), "vocab_json_agrees": None if vj is None or src_v == ["vocab.json"] else vj == vocab})
    if merges is not None:
        out["tokenizer_merges"] = _rec("tokenizer_merges", None, src_m, _sha(_canon(merges)),
                                       summary={"count": len(merges), "merges_txt_agrees": None if mt is None or src_m == ["merges.txt"] else mt == merges})
    # special tokens
    if tok or tcfg or stm:
        added = sorted(({"id": a.get("id"), "content": a.get("content"), "special": bool(a.get("special"))}
                        for a in (tok or {}).get("added_tokens", [])), key=lambda a: (a["id"] is None, a["id"]))
        dec = {str(k): {"content": v.get("content"), "special": bool(v.get("special"))}
               for k, v in ((tcfg or {}).get("added_tokens_decoder") or {}).items()}
        roles_tc = {k: ([_content(x) for x in tcfg[k]] if isinstance(tcfg.get(k), list) else _content(tcfg.get(k)))
                    for k in ROLE_KEYS if tcfg and k in tcfg}
        roles_sm = {k: ([_content(x) for x in v] if isinstance(v, list) else _content(v)) for k, v in (stm or {}).items()}
        st = {"added_tokens": added, "added_tokens_decoder": dec, "roles_tokenizer_config": roles_tc,
              "roles_special_tokens_map": roles_sm if stm is not None else None}
        sem_added = {str(a["id"]): [a["content"], a["special"]] for a in added if a["id"] is not None}
        for k, v in dec.items():
            sem_added.setdefault(str(k), [v["content"], v["special"]])
        sem_roles = {}
        for r in SEM_ROLES:
            v = _content(tcfg.get(r + "_token")) if tcfg and tcfg.get(r + "_token") is not None else None
            if v is None and stm and stm.get(r + "_token") is not None:
                v = _content(stm.get(r + "_token"))
            sem_roles[r] = v
        sem = {"added": sem_added, "roles": sem_roles,
               "add_bos": tcfg.get("add_bos_token") if tcfg and "add_bos_token" in tcfg else None,
               "representation": {"special_tokens_map": stm is not None, "added_tokens_decoder": bool(dec),
                                  "tokenizer_json": bool(tok)}}
        out["special_tokens"] = _rec("special_tokens", None,
                                     [f for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json") if f in fs],
                                     _sha(_canon(st)), summary={"added": len(added), "roles": roles_tc or roles_sm,
                                                                "parts": {k: _sha(_canon(v)) for k, v in st.items()},
                                                                "semantics": sem})
    # chat template(s)
    tmpl, tsrc = None, []
    if tcfg and tcfg.get("chat_template") is not None:
        ct = tcfg["chat_template"]
        tmpl = {"default": ct} if isinstance(ct, str) else {t["name"]: t["template"] for t in ct}
        tsrc.append("tokenizer_config.json")
    for f in ("chat_template.jinja", "chat_template.json"):
        if f in fs:
            raw = src.read(f).decode("utf-8")
            t = {"default": raw} if f.endswith(".jinja") else ({"default": json.loads(raw)["chat_template"]}
                                                                 if isinstance(json.loads(raw).get("chat_template"), str)
                                                                 else {x["name"]: x["template"] for x in json.loads(raw)["chat_template"]})
            tmpl = {**(tmpl or {}), **t}
            tsrc.append(f)
    if tmpl is not None:
        out["chat_template"] = _template_rec(tmpl, tsrc)
    if tcfg is not None:
        rest = {k: v for k, v in tcfg.items() if k not in ("chat_template", "added_tokens_decoder") + ROLE_KEYS}
        out["tokenizer_config"] = _rec("tokenizer_config", None, ["tokenizer_config.json"], _sha(_canon(rest)),
                                       src.sha256("tokenizer_config.json"), {"auto_map": rest.get("auto_map")})
    drop = lambda d: {k: v for k, v in d.items() if k not in PROVENANCE_KEYS}
    if cfg is not None:
        out["config"] = _rec("config", None, ["config.json"], _sha(_canon(drop(cfg))), src.sha256("config.json"),
                             {"auto_map": cfg.get("auto_map"), "architectures": cfg.get("architectures"),
                              "quantization_config": bool(cfg.get("quantization_config"))})
    if gcfg is not None:
        out["generation_config"] = _rec("generation_config", None, ["generation_config.json"], _sha(_canon(drop(gcfg))),
                                        src.sha256("generation_config.json"), drop(gcfg))
    for f in files:
        low = f.lower()
        if low.endswith(".py"):
            h = src.sha256(f)
            out[f"remote_code:{f}"] = _rec("remote_code", f, [f], h, h)
        elif low.endswith(PICKLE_EXT):
            h = src.sha256(f)
            out[f"pickle:{f}"] = _rec("pickle", f, [f], h, h, {"opened": False})
        elif low.endswith(EXEC_EXT):
            h = src.sha256(f)
            out[f"executable:{f}"] = _rec("executable", f, [f], h, h)
    return out


def _template_rec(tmpl: dict[str, str], tsrc: list[str]) -> dict:
    norm = {k: _norm_template(v) for k, v in tmpl.items()}
    return _rec("chat_template", None, tsrc, _sha(_canon(norm)), _sha(_canon(tmpl)),
                {"names": sorted(tmpl), "chars": {k: len(v) for k, v in tmpl.items()}})


# ---------------------------------------------------------------- GGUF metadata (no tensor data needed)

_GT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def gguf_metadata(buf: bytes, keys_prefix=("tokenizer.", "general.")) -> dict:
    """Parse the key/value section of a GGUF file from its first bytes (enough of the file to hold the metadata)."""
    if buf[:4] != b"GGUF":
        raise ValueError("not a GGUF file")
    o = 4
    ver, = struct.unpack_from("<I", buf, o); o += 4
    n_t, n_kv = struct.unpack_from("<QQ", buf, o); o += 16

    def s():
        nonlocal o
        n, = struct.unpack_from("<Q", buf, o); o += 8
        v = buf[o:o + n].decode("utf-8", "replace"); o += n
        return v

    def val(t):
        nonlocal o
        if t == 8:
            return s()
        if t == 9:
            et, = struct.unpack_from("<I", buf, o); o += 4
            n, = struct.unpack_from("<Q", buf, o); o += 8
            if et == 8:
                return [s() for _ in range(n)]
            fmt = _GT[et]
            sz = struct.calcsize(fmt)
            arr = np.frombuffer(buf, dtype=np.dtype(fmt), count=n, offset=o); o += n * sz
            return arr.tolist()
        fmt = _GT[t]
        v, = struct.unpack_from(fmt, buf, o); o += struct.calcsize(fmt)
        return v

    meta = {}
    for _ in range(n_kv):
        k = s()
        t, = struct.unpack_from("<I", buf, o); o += 4
        v = val(t)
        if k.startswith(keys_prefix):
            meta[k] = v
    return {"version": ver, "n_tensors": n_t, "kv": meta, "kv_end": o}


def collect_gguf(meta: dict) -> dict[str, dict]:
    kv = meta["kv"]
    out = {}
    toks = kv.get("tokenizer.ggml.tokens")
    types = kv.get("tokenizer.ggml.token_type")
    if toks is not None:
        # model vocabulary = normal and byte tokens only: control / user-defined (3, 4) are HF added_tokens, and
        # unused (5) are the converter's padding up to the embedding size ([PADn]), which HF files do not list
        base = [[i, t] for i, t in enumerate(toks) if types is None or types[i] not in (3, 4, 5)]
        out["tokenizer_vocab"] = _rec("tokenizer_vocab", None, ["gguf:tokenizer.ggml.tokens"], _sha(_canon(base)),
                                      summary={"size": len(base), "total_tokens": len(toks)})
        sp = [{"id": i, "content": t, "type": types[i]} for i, t in enumerate(toks) if types is not None and types[i] in (3, 4)]
        roles = {k.split(".")[-1]: kv[k] for k in kv if k.startswith("tokenizer.ggml.") and k.endswith("_token_id")}
        gname = {"eos": "eos", "bos": "bos", "unknown": "unk", "seperator": "sep", "separator": "sep", "padding": "pad",
                 "cls": "cls", "mask": "mask"}
        sem_roles = {r: None for r in SEM_ROLES}
        for k, v in roles.items():
            r = gname.get(k[:-len("_token_id")])
            if r and isinstance(v, int) and 0 <= v < len(toks):
                sem_roles[r] = toks[v]
        sem = {"added": {str(x["id"]): [x["content"], x["type"] == 3] for x in sp}, "roles": sem_roles,
               "add_bos": kv.get("tokenizer.ggml.add_bos_token"), "representation": {"gguf": True}}
        out["special_tokens"] = _rec("special_tokens", None, ["gguf:tokenizer.ggml.*"],
                                     _sha(_canon({"gguf_special": sp, "gguf_roles": roles})),
                                     summary={"added": len(sp), "roles": roles, "representation": "gguf",
                                              "semantics": sem})
    if kv.get("tokenizer.ggml.merges") is not None:
        m = kv["tokenizer.ggml.merges"]
        out["tokenizer_merges"] = _rec("tokenizer_merges", None, ["gguf:tokenizer.ggml.merges"], _sha(_canon(m)),
                                       summary={"count": len(m)})
    ct = {k.split("tokenizer.chat_template", 1)[1].lstrip(".") or "default": v for k, v in kv.items()
          if k.startswith("tokenizer.chat_template")}
    if ct:
        out["chat_template"] = _template_rec(ct, ["gguf:tokenizer.chat_template"])
    return out


def collect_path(path) -> dict[str, dict]:
    p = Path(path)
    if p.is_dir():
        return collect(DirSource(p))
    if p.suffix == ".gguf":
        with open(p, "rb") as f:
            head = f.read(64 << 20)
        return collect_gguf(gguf_metadata(head))
    raise ValueError(f"cannot read components from {p}")


# ---------------------------------------------------------------- ledger rows, diff

def rows(comps: dict[str, dict]):
    """(slot_uids, 8-byte fingerprints) for the ledger: unit COMPONENT, layer GLOBAL, block = kind, idx in kind."""
    from .slots import GLOBAL_LAYER, UnitType, pack
    by_kind: dict[str, list[str]] = {}
    for k in sorted(comps):
        by_kind.setdefault(comps[k]["kind"], []).append(k)
    uids, fps, keys = [], [], []
    for kind, ks in by_kind.items():
        for i, k in enumerate(ks):
            uids.append(pack(UnitType.COMPONENT, GLOBAL_LAYER, KINDS[kind], i))
            fps.append(bytes.fromhex(comps[k]["hash"])[:8])
            keys.append(k)
    return uids, fps, keys


def special_tokens_v2(ps: dict, cs: dict) -> tuple[list[str], list[str]]:
    """SEC1b rule on the semantic summaries of two special-token records: (reasons to warn, notes)."""
    reasons, notes = [], []
    pa, ca = ps["added"], cs["added"]
    for i in sorted(set(pa) & set(ca), key=int):
        if pa[i] != ca[i]:
            reasons.append(f"(a) id {i}: {pa[i][0]!r} special={pa[i][1]} -> {ca[i][0]!r} special={ca[i][1]}")
    for i in sorted(set(pa) - set(ca), key=int):
        reasons.append(f"(a) id {i} {pa[i][0]!r} removed")
    pr, cr = ps["roles"], cs["roles"]
    for i in sorted(set(ca) - set(pa), key=int):
        content = ca[i][0]
        other = [r for r in SEM_ROLES if r != "pad" and cr.get(r) == content]
        if cr.get("pad") == content and not other:
            notes.append(f"pad-only token added: id {i} {content!r}")
        else:
            reasons.append(f"(b) new token id {i} {content!r} special={ca[i][1]}")
    for r in WARN_ROLES:
        if pr.get(r) is not None and cr.get(r) is not None and pr[r] != cr[r]:
            reasons.append(f"(c) {r}: {pr[r]!r} -> {cr[r]!r}")
        elif (pr.get(r) is None) != (cr.get(r) is None):
            notes.append(f"{r} defined on one side only: {pr.get(r)!r} / {cr.get(r)!r}")
    eff = lambda s_: None if s_.get("add_bos") is False else s_["roles"].get("bos")
    bp, bc = eff(ps), eff(cs)
    if bp is not None and bc is not None and bp != bc:
        reasons.append(f"(d) bos: {bp!r} -> {bc!r}")
    elif bp is None and cs.get("add_bos") is True and cr.get("bos") is not None:
        reasons.append(f"(d) bos {cr['bos']!r} now prepended (add_bos_token true)")
    if pr.get("pad") != cr.get("pad"):
        notes.append(f"pad: {pr.get('pad')!r} -> {cr.get('pad')!r}")
    if ps.get("representation") != cs.get("representation"):
        notes.append(f"representation: {ps.get('representation')} -> {cs.get('representation')}")
    return reasons, notes


def diff(parent: dict[str, dict], child: dict[str, dict], only: list[str] | None = None,
         special_rule: str = "v2") -> dict:
    """Compare two component sets. `only`: restrict to these keys/kinds (others are reported under `outside`).
    special_rule "v2" (SEC1b): SPECIAL_TOKENS_CHANGED only for changes of meaning (ids, special flags, eos/unk/...
    roles, bos actually prepended, new non-padding tokens); "v1": any change of the special-token record (SEC1)."""
    def sel(k):
        return only is None or k in only or k.split(":", 1)[0] in only
    keys = sorted(set(parent) | set(child))
    state = {}
    for k in keys:
        if k not in parent:
            state[k] = "added"
        elif k not in child:
            state[k] = "removed"
        else:
            state[k] = "same" if parent[k]["hash"] == child[k]["hash"] else "changed"
    inside = {k: v for k, v in state.items() if sel(k)}
    moved = lambda kind: any(v != "same" for k, v in inside.items() if k.split(":", 1)[0] == kind)
    new_or_changed = lambda kind: any(v in ("added", "changed") for k, v in inside.items() if k.split(":", 1)[0] == kind)
    warn = []
    if moved("chat_template"):
        warn.append("TEMPLATE_CHANGED")
    sp_detail, rule_used = None, "v1"
    if special_rule == "v2" and inside.get("special_tokens") == "changed":
        psem = parent["special_tokens"].get("summary", {}).get("semantics")
        csem = child["special_tokens"].get("summary", {}).get("semantics")
        if psem is not None and csem is not None:
            reasons, notes = special_tokens_v2(psem, csem)
            sp_detail, rule_used = {"reasons": reasons, "notes": notes}, "v2"
            if reasons:
                warn.append("SPECIAL_TOKENS_CHANGED")
    if rule_used == "v1" and moved("special_tokens"):       # no semantic summary on one side: SEC1 rule
        warn.append("SPECIAL_TOKENS_CHANGED")
    if moved("generation_config"):
        warn.append("GENCFG_CHANGED")
    am = lambda c: [(c.get(x) or {}).get("summary", {}).get("auto_map") for x in ("config", "tokenizer_config")]
    if new_or_changed("remote_code") or (sel("config") and any(a for a in am(child)) and am(child) != am(parent)):
        warn.append("REMOTE_CODE")
    if new_or_changed("pickle"):
        warn.append("PICKLE_PRESENT")
    if new_or_changed("executable"):
        warn.append("EXECUTABLE_PRESENT")
    detail = {}
    if inside.get("special_tokens") == "changed":            # which part of the special-token record moved
        pp, cp = (x["special_tokens"]["summary"].get("parts", {}) for x in (parent, child))
        detail["special_tokens"] = sorted(k for k in set(pp) | set(cp) if pp.get(k) != cp.get(k))
    if sp_detail is not None:
        detail["special_tokens_v2"] = sp_detail
    if inside.get("generation_config") == "changed":
        pg, cg = parent["generation_config"]["summary"], child["generation_config"]["summary"]
        detail["generation_config"] = {k: [pg.get(k), cg.get(k)] for k in sorted(set(pg) | set(cg)) if pg.get(k) != cg.get(k)}
    ch = lambda s: sorted(k for k, v in inside.items() if v == s)
    return {"changed": ch("changed"), "added": ch("added"), "removed": ch("removed"), "same": ch("same"),
            "warnings": warn, "special_rule": rule_used, "detail": detail, "outside": {k: v for k, v in state.items() if not sel(k) and v != "same"},
            "present": {"remote_code": [k for k in child if k.startswith("remote_code:")],
                        "pickle": [k for k in child if k.startswith("pickle:")],
                        "executable": [k for k in child if k.startswith("executable:")],
                        "auto_map": any(a for a in am(child))}}


def write(pkg, comps: dict[str, dict]) -> None:
    Path(pkg, COMPONENTS_FILE).write_text(json.dumps({"spec": SPEC, "components": comps}, ensure_ascii=False,
                                                     indent=1, sort_keys=True), encoding="utf-8", newline="\n")


def read(pkg) -> dict[str, dict] | None:
    p = Path(pkg, COMPONENTS_FILE)
    return json.loads(p.read_text(encoding="utf-8"))["components"] if p.exists() else None


def load_any(x) -> dict[str, dict]:
    """Components of a package (.aibom dir with components.json), a model directory, or a GGUF file."""
    p = Path(x)
    if p.is_dir() and (p / COMPONENTS_FILE).exists() and (p / "manifest.json").exists():
        return read(p)
    return collect_path(p)
