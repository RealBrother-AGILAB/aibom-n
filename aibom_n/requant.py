"""Reproducible-quantization check (dev18, QREP1).

A requantized release can stay within one quantization step of its master and still differ from an honest
quantization of it: an adversary picks the other rounding direction for chosen weights. Slot sketches cannot see
that, so `verify` calls such a release REQUANTIZED. This check instead rebuilds the release from the master with the
declared recipe (tool and commit, intermediate type, quantization type, threads, importance matrix) and compares the
two files tensor by tensor and block by block:

* REPRODUCED - same tensor names, types and shapes, and every byte of tensor data equal;
* DEVIATED   - anything else; differing rows and blocks are mapped back to slots.

Mapping (GGUF rows are the output dimension of a weight): gate/up row i -> FFN neuron i; router row e -> router
row e; q rows -> query head (row // head_dim); k/v rows -> KV group (row // head_dim); down and o are column-blocked,
so a differing block there names the range of neurons or heads it covers; every other tensor is reported whole.

Scope (v1): llama.cpp GGUF quantization. Reproduction is claimed for the same build only (commit and compile flags);
other CPUs or compilers may round differently.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .slots import DENSE_BLOCK, GLOBAL_LAYER, SlotId, UnitType

RECIPE_TYPE = "aibom-n/quant-recipe/v1"
_RECIPE_KEYS = {"type", "tool", "commit", "outtype", "qtype", "threads", "imatrix_sha256", "convert_args",
                "quantize_args", "note"}


class RecipeError(ValueError):
    pass


def load_recipe(src) -> dict:
    r = dict(src) if isinstance(src, dict) else json.loads(Path(src).read_text(encoding="utf-8"))
    unknown = set(r) - _RECIPE_KEYS
    if unknown:
        raise RecipeError(f"unknown recipe keys: {sorted(unknown)}")
    r.setdefault("type", RECIPE_TYPE)
    if r["type"] != RECIPE_TYPE:
        raise RecipeError(f"recipe type must be {RECIPE_TYPE}")
    if r.get("tool") != "llama.cpp":
        raise RecipeError("only tool 'llama.cpp' is supported")
    for k in ("commit", "outtype", "qtype"):
        if not r.get(k):
            raise RecipeError(f"recipe needs '{k}'")
    r.setdefault("threads", 1)
    r.setdefault("imatrix_sha256", None)
    r.setdefault("convert_args", [])
    r.setdefault("quantize_args", [])
    return r


def llama_commit(llama_dir) -> str:
    d = Path(llama_dir)
    out = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True)
    if out.returncode != 0:
        raise RecipeError(f"{d}: not a llama.cpp git checkout")
    return out.stdout.strip()


def _run(cmd, env=None) -> dict:
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    out = p.stdout.read()
    _, status, ru = os.wait4(p.pid, 0)
    rc = os.waitstatus_to_exitcode(status)
    if rc != 0:
        raise RuntimeError(f"{Path(cmd[1] if cmd[0] == sys.executable else cmd[0]).name} failed ({rc}):\n"
                           f"{out.decode(errors='replace')[-2000:]}")
    return {"s": round(time.time() - t0, 1), "maxrss_GB": round(ru.ru_maxrss / 1e6, 2)}


def build(master, recipe: dict, llama_dir, out_path, tmp_dir, imatrix=None) -> dict:
    """Rebuild a release: master -> intermediate GGUF (recipe outtype) -> llama-quantize (recipe qtype)."""
    recipe = load_recipe(recipe)
    llama_dir = Path(llama_dir)
    have = llama_commit(llama_dir)
    if have != recipe["commit"]:
        raise RecipeError(f"llama.cpp checkout is {have}, recipe needs {recipe['commit']}")
    if recipe["imatrix_sha256"]:
        if not imatrix or hashlib.sha256(Path(imatrix).read_bytes()).hexdigest() != recipe["imatrix_sha256"]:
            raise RecipeError("recipe names an importance matrix: pass the file with that sha256")
    tmp = Path(tmp_dir)
    tmp.mkdir(parents=True, exist_ok=True)
    mid = tmp / f"aibomn-requant-{os.getpid()}-{time.time_ns()}.{recipe['outtype']}.gguf"
    env = dict(os.environ, PYTHONPATH=str(llama_dir / "gguf-py"))
    steps = {}
    try:
        steps["convert"] = _run([sys.executable, str(llama_dir / "convert_hf_to_gguf.py"), str(master),
                                 "--outtype", recipe["outtype"], "--outfile", str(mid), *recipe["convert_args"]], env)
        steps["intermediate_bytes"] = mid.stat().st_size
        q = [str(llama_dir / "build" / "bin" / "llama-quantize"), *recipe["quantize_args"]]
        if recipe["imatrix_sha256"]:
            q += ["--imatrix", str(imatrix)]
        steps["quantize"] = _run(q + [str(mid), str(out_path), recipe["qtype"], str(recipe["threads"])])
    finally:
        if mid.exists():
            mid.unlink()
    return steps


def _rows(t) -> np.ndarray:
    """Tensor data as (rows, bytes per row), rows = every dimension but the innermost (GGUF ne0)."""
    a = np.ascontiguousarray(t.data)
    ne0 = int(t.shape[0])
    n = int(np.prod([int(x) for x in t.shape]))
    b = a.view(np.uint8).reshape(-1)
    return b.reshape(n // ne0, -1)


def _dims(t) -> list[int]:
    """GGUF dimensions without trailing 1s: writers differ in whether they pad to 4 dims."""
    ne = [int(x) for x in t.shape]
    while len(ne) > 1 and ne[-1] == 1:
        ne.pop()
    return ne


def _block(t) -> tuple[int, int]:
    """(elements per block, bytes per block) for a tensor's type."""
    from gguf.constants import GGML_QUANT_SIZES
    return GGML_QUANT_SIZES[t.tensor_type]


def compare(release, rebuilt, max_rows: int = 100000) -> dict:
    """Tensor-by-tensor, block-by-block comparison of two GGUF files."""
    from gguf import GGUFReader
    ra, rb = GGUFReader(str(release)), GGUFReader(str(rebuilt))
    ta = {t.name: t for t in ra.tensors}
    tb = {t.name: t for t in rb.tensors}
    out = {"only_in_release": sorted(set(ta) - set(tb)), "only_in_rebuilt": sorted(set(tb) - set(ta)),
           "tensors": {}, "type_or_shape_differs": [], "bytes_compared": 0, "bytes_differing": 0,
           "blocks_compared": 0, "blocks_differing": 0}
    for name in sorted(set(ta) & set(tb)):
        a, b = ta[name], tb[name]
        if a.tensor_type != b.tensor_type or _dims(a) != _dims(b):
            out["type_or_shape_differs"].append({"name": name, "release": [a.tensor_type.name, _dims(a)],
                                                 "rebuilt": [b.tensor_type.name, _dims(b)]})
            continue
        A, B = _rows(a), _rows(b)
        bs, ts = _block(a)
        nb = A.shape[1] // ts
        diff = (A.reshape(A.shape[0], nb, ts) != B.reshape(B.shape[0], nb, ts)).any(axis=2)
        out["bytes_compared"] += A.size
        out["bytes_differing"] += int((A != B).sum())
        out["blocks_compared"] += diff.size
        nd = int(diff.sum())
        out["blocks_differing"] += nd
        rec = {"type": a.tensor_type.name, "shape": _dims(a), "block_elems": int(bs),
               "rows": int(A.shape[0]), "blocks_per_row": int(nb), "blocks_differing": nd}
        if nd:
            rows = np.nonzero(diff.any(axis=1))[0]
            rec["rows_differing"] = int(rows.size)
            rec["diff"] = {int(r): np.nonzero(diff[r])[0].astype(int).tolist() for r in rows[:max_rows]}
        out["tensors"][name] = rec
    return out


def _meta(path) -> dict:
    from gguf import GGUFReader
    f = GGUFReader(str(path)).fields
    get = lambda k, d=None: f[k].contents() if k in f else d
    a = get("general.architecture", "llama")
    n_head = get(f"{a}.attention.head_count")
    hidden = get(f"{a}.embedding_length")
    return {"arch": a, "n_head": n_head, "n_kv": get(f"{a}.attention.head_count_kv", n_head),
            "head_dim": get(f"{a}.attention.key_length") or (hidden // n_head if n_head else None)}


def _slot(ut: UnitType, layer: int, idx: int, block: int = DENSE_BLOCK) -> str:
    return str(SlotId(ut, layer, block, idx))


def to_slots(cmp: dict, meta: dict) -> dict:
    """Map differing rows/blocks to slots. Row-owned slots are exact; column-blocked ones are ranges."""
    hd = meta["head_dim"]
    exact, ranges, whole = set(), [], []
    for name, rec in cmp["tensors"].items():
        if not rec["blocks_differing"]:
            continue
        m = re.match(r"^blk\.(\d+)\.(\w+)\.(weight|bias)$", name)
        if not m:
            whole.append(name)
            continue
        layer, kind = int(m.group(1)), m.group(2)
        out_dim = rec["shape"][1] if len(rec["shape"]) > 1 else None
        for r, blocks in rec["diff"].items():
            if kind in ("ffn_gate", "ffn_up"):
                exact.add(_slot(UnitType.FFN_NEURON, layer, r))
            elif kind in ("ffn_gate_exps", "ffn_up_exps"):
                exact.add(_slot(UnitType.FFN_NEURON, layer, r % out_dim, r // out_dim))
            elif kind == "ffn_gate_inp":
                exact.add(_slot(UnitType.ROUTER_ROW, layer, 0, r))
            elif kind == "attn_q":
                exact.add(_slot(UnitType.ATTN_HEAD, layer, r // hd))
            elif kind in ("attn_k", "attn_v"):
                exact.add(_slot(UnitType.PROJ_ROW, layer, r // hd))
            elif kind in ("ffn_down", "ffn_down_exps", "attn_output"):
                bs = rec["block_elems"]
                for b in blocks:
                    lo, hi = b * bs, (b + 1) * bs - 1
                    if kind == "attn_output":
                        ranges.append({"tensor": name, "row": r, "heads": [lo // hd, hi // hd]})
                    else:
                        e = r // rec["shape"][1] if kind == "ffn_down_exps" else None
                        ranges.append({"tensor": name, "row": r, "neurons": [lo, hi], **({"expert": e} if e is not None else {})})
            else:
                whole.append(name)
                break
    return {"exact": sorted(exact), "column_ranges": ranges[:10000], "column_ranges_total": len(ranges),
            "whole_tensors": sorted(set(whole))}


def check(release, master, recipe, llama_dir, tmp_dir, imatrix=None, keep_rebuilt=None) -> dict:
    recipe = load_recipe(recipe)
    t0 = time.time()
    tmp = Path(tmp_dir)
    rebuilt = Path(keep_rebuilt) if keep_rebuilt else tmp / f"aibomn-rebuilt-{os.getpid()}-{time.time_ns()}.gguf"
    try:
        steps = build(master, recipe, llama_dir, rebuilt, tmp, imatrix)
        t1 = time.time()
        cmp = compare(release, rebuilt)
        steps["compare_s"] = round(time.time() - t1, 1)
        slots = to_slots(cmp, _meta(release))
    finally:
        if not keep_rebuilt and rebuilt.exists():
            rebuilt.unlink()
    same = (not cmp["only_in_release"] and not cmp["only_in_rebuilt"] and not cmp["type_or_shape_differs"]
            and cmp["bytes_differing"] == 0)
    res = {"verdict": "reproduced" if same else "deviated", "recipe": recipe,
           "release_sha256": _sha256(release), "steps": steps, "seconds": round(time.time() - t0, 1),
           "tensors_compared": len(cmp["tensors"]), "blocks_compared": cmp["blocks_compared"],
           "blocks_differing": cmp["blocks_differing"], "bytes_differing": cmp["bytes_differing"],
           "only_in_release": cmp["only_in_release"], "only_in_rebuilt": cmp["only_in_rebuilt"],
           "type_or_shape_differs": cmp["type_or_shape_differs"], "slots": slots,
           "per_type": _per_type(cmp)}
    return res


def _per_type(cmp: dict) -> dict:
    agg = {}
    for rec in cmp["tensors"].values():
        a = agg.setdefault(rec["type"], {"tensors": 0, "blocks": 0, "blocks_differing": 0})
        a["tensors"] += 1
        a["blocks"] += rec["rows"] * rec["blocks_per_row"]
        a["blocks_differing"] += rec["blocks_differing"]
    for a in agg.values():
        a["fraction_differing"] = round(a["blocks_differing"] / a["blocks"], 6) if a["blocks"] else 0.0
    return agg


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()
