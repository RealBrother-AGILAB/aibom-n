"""from-mergekit: turn a mergekit YAML into AIBOM-N lineage.

Two config shapes are understood:

* slices (passthrough / frankenmerge, or per-slice slerp/linear): output layer i
  comes from a known source layer -> attribution is exact.
* models + merge_method (linear, slerp, ties, dare_*, task_arithmetic, ...):
  every layer mixes all models -> attribution uses the merge parameters
  (weight / t), recorded as a heuristic in the lock file.

If the merged model's weights are given, every slot (neuron, head, ...) is
minted and inherits the lineage of its layer. Otherwise a layer-level ledger
(unit_type LAYER) is written without fingerprints.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from .ledger import LEDGER_FILE, Ledger
from .manifest import LOCK, load_key, write_manifest
from .ops import fingerprint_model
from .slots import DENSE_BLOCK, GLOBAL_LAYER, SlotId, Status, UnitType, pack
from .tensors import Checkpoint
from .fingerprint import DEFAULT_K, DEFAULT_SEED, SCALE

TASK_VECTOR = {"ties", "dare_ties", "dare_linear", "task_arithmetic", "breadcrumbs", "breadcrumbs_ties",
               "della", "della_linear", "model_stock", "sce"}


def _scalar(v, layer_pos: float, warnings: list[str], key: str):
    """Resolve a mergekit parameter value to one number for a layer position in [0, 1]."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v):
        if len(v) == 1:
            return float(v[0])
        return float(np.interp(layer_pos, np.linspace(0, 1, len(v)), v))   # gradient
    if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
        default = [x for x in v if "filter" not in x]
        if default:
            return _scalar(default[0].get("value"), layer_pos, warnings, key)
        vals = [_scalar(x.get("value"), layer_pos, warnings, key) for x in v]
        vals = [x for x in vals if x is not None]
        warnings.append(f"{key}: per-filter values averaged for attribution")
        return float(np.mean(vals)) if vals else None
    warnings.append(f"{key}: unsupported value {v!r}, ignored")
    return None


def _mix(method: str, sources: list[dict], base: str | None, pos: float, warnings: list[str]) -> dict[str, float]:
    """Attribution weights for one output layer: model name -> share (sums to 1)."""
    names = [s["model"] for s in sources]
    if method == "passthrough" or len(names) == 1:
        return {names[0]: 1.0}
    if method == "slerp":
        t = None
        for s in sources:
            t = t if t is not None else _scalar((s.get("parameters") or {}).get("t"), pos, warnings, "t")
        t = 0.5 if t is None else t
        b = base if base in names else names[0]
        other = [n for n in names if n != b][0]
        return {b: 1 - t, other: t}
    if method in TASK_VECTOR:
        w = {}
        for s in sources:
            if s["model"] == base:
                continue
            p = s.get("parameters") or {}
            weight = _scalar(p.get("weight"), pos, warnings, "weight")
            density = _scalar(p.get("density"), pos, warnings, "density")
            w[s["model"]] = (1.0 if weight is None else weight) * (1.0 if density is None else density)
        shares = {base: 1.0} if base else {}
        shares.update({k: abs(v) for k, v in w.items()})
        z = sum(shares.values()) or 1.0
        if base is None:
            warnings.append(f"{method}: no base_model, shares from weights only")
        return {k: v / z for k, v in shares.items()}
    # linear and anything else weight-based
    w = {}
    for s in sources:
        weight = _scalar((s.get("parameters") or {}).get("weight"), pos, warnings, "weight")
        w[s["model"]] = 1.0 if weight is None else abs(weight)
    z = sum(w.values()) or 1.0
    return {k: v / z for k, v in w.items()}


def parse(config: dict, num_layers: int | None = None) -> dict:
    method = config.get("merge_method", "passthrough")
    base = config.get("base_model")
    warnings: list[str] = []
    layers: list[dict] = []
    if "slices" in config:
        out = 0
        for sl in config["slices"]:
            srcs = sl["sources"]
            rng = [s.get("layer_range") for s in srcs]
            if any(r is None for r in rng):
                raise ValueError("every slice source needs layer_range")
            n = rng[0][1] - rng[0][0]
            if any(r[1] - r[0] != n for r in rng):
                raise ValueError("sources in one slice must span the same number of layers")
            for j in range(n):
                pos = j / max(n - 1, 1)
                shares = _mix(method, srcs, base or sl.get("base_model"), pos, warnings)
                src_layer = {s["model"]: s["layer_range"][0] + j for s in srcs}
                layers.append({"layer": out, "sources": [{"model": m, "layer": src_layer[m], "weight": round(w, 6)}
                                                         for m, w in shares.items()]})
                out += 1
        attribution = "exact" if method == "passthrough" else "parameter-weight heuristic"
    elif "models" in config:
        if not num_layers:
            raise ValueError("models-style config: pass num_layers (or a merged/source model with config.json)")
        srcs = list(config["models"])
        if base and base not in [s["model"] for s in srcs]:
            srcs.append({"model": base})
        for L in range(num_layers):
            pos = L / max(num_layers - 1, 1)
            shares = _mix(method, srcs, base, pos, warnings)
            layers.append({"layer": L, "sources": [{"model": m, "layer": L, "weight": round(w, 6)}
                                                   for m, w in shares.items()]})
        attribution = "exact" if len(srcs) == 1 else "parameter-weight heuristic"
    else:
        raise ValueError("unrecognised mergekit config: needs 'slices' or 'models'")
    models = []
    for L in layers:
        for s in L["sources"]:
            if s["model"] not in models:
                models.append(s["model"])
    global_src = config.get("tokenizer_source") if config.get("tokenizer_source") not in (None, "union", "base") else None
    global_src = global_src or base or layers[0]["sources"][0]["model"]
    if global_src not in models:
        models.append(global_src)
    return {"merge_method": method, "base_model": base, "attribution": attribution, "layers": layers,
            "models": models, "global_source": global_src, "warnings": sorted(set(warnings))}


def from_mergekit(config_path, out, merged_model=None, source_dirs: dict[str, str] | None = None,
                  licenses: dict[str, str] | None = None, num_layers: int | None = None,
                  name: str | None = None, key_path=None) -> dict:
    config_path = Path(config_path)
    raw = config_path.read_bytes()
    cfg = yaml.safe_load(raw)
    source_dirs = source_dirs or {}
    licenses = licenses or {}
    ckpt = Checkpoint(merged_model) if merged_model else None
    if num_layers is None:
        if ckpt is not None and ckpt.config.get("num_hidden_layers"):
            num_layers = ckpt.config["num_hidden_layers"]
        else:
            for d in source_dirs.values():
                c = Checkpoint(d).config
                if c.get("num_hidden_layers"):
                    num_layers = c["num_hidden_layers"]
                    break
    lin = parse(cfg, num_layers)
    ref = {m: i + 1 for i, m in enumerate(lin["models"])}
    origins = []
    for m in lin["models"]:
        oh = Checkpoint(source_dirs[m]).origin_hash() if m in source_dirs else None
        origins.append({"ref": ref[m], "name": m, "origin_hash": oh, "license": licenses.get(m, "unknown")})
    by_layer = {L["layer"]: L for L in lin["layers"]}
    multi = len(lin["models"]) > 1

    def dominant(L: int):
        if L == GLOBAL_LAYER or L not in by_layer:
            return ref[lin["global_source"]], None
        s = max(by_layer[L]["sources"], key=lambda x: x["weight"])
        return ref[s["model"]], s["layer"]

    pkg = Path(out)
    pkg.mkdir(parents=True, exist_ok=True)
    status = Status.ACTIVE | (Status.TRANSPLANTED if multi else 0)
    if ckpt is not None:
        _, uid, fps, sk, nm = fingerprint_model(ckpt)
        oref, ouid = [], []
        for u in uid:
            s = SlotId.from_uid(int(u))
            r, src_layer = dominant(s.layer_id)
            oref.append(r)
            ouid.append(pack(s.unit_type, src_layer if src_layer is not None else s.layer_id,
                             s.block_id, s.unit_idx))
        led = Ledger(uid, np.full(len(uid), status, np.uint8), np.array(oref, np.uint16),
                     origin_slot_uid=np.array(ouid, np.uint64), weight_fp_b3=fps, sketch=sk, norm_f16=nm).sorted()
        model_hash = ckpt.origin_hash()
        level = "slot"
    else:
        uids, oref, ouid = [], [], []
        for L in lin["layers"]:
            r, src_layer = dominant(L["layer"])
            uids.append(pack(UnitType.LAYER, L["layer"], DENSE_BLOCK, 0))
            oref.append(r)
            ouid.append(pack(UnitType.LAYER, src_layer, DENSE_BLOCK, 0))
        led = Ledger(np.array(uids, np.uint64), np.full(len(uids), status, np.uint8), np.array(oref, np.uint16),
                     origin_slot_uid=np.array(ouid, np.uint64)).sorted()
        model_hash = None
        level = "layer"
    led.write(pkg / LEDGER_FILE)

    share: dict[str, float] = defaultdict(float)
    for L in lin["layers"]:
        for s in L["sources"]:
            share[s["model"]] += s["weight"] / len(lin["layers"])
    lock = {
        "schema": "aibom-n/assembly-lock/0.2",
        "deployment_mode": "merge",
        "merge_method": lin["merge_method"],
        "base_model": lin["base_model"],
        "attribution": lin["attribution"],
        "mergekit_config_sha256": hashlib.sha256(raw).hexdigest(),
        "global_tensors_source": lin["global_source"],
        "layers": [{"layer": L["layer"], "sources": [{"ref": ref[s["model"]], "layer": s["layer"],
                                                      "weight": s["weight"]} for s in L["sources"]]}
                   for L in lin["layers"]],
        "warnings": lin["warnings"],
    }
    import json
    (pkg / LOCK).write_text(json.dumps(lock, indent=2), encoding="utf-8", newline="\n")
    (pkg / "mergekit.yaml").write_bytes(raw)
    manifest = {
        "model": {"name": name or (Path(merged_model).name if merged_model else config_path.stem),
                  "license": "see origins", "origin_hash": model_hash,
                  "architecture": "merge", "n_layers": len(lin["layers"])},
        "profile": "generic",
        "ledger_level": level,
        "sketch": {"alg": "rademacher-int8", "seed": DEFAULT_SEED, "k": DEFAULT_K, "scale": SCALE} if ckpt else None,
        "origins": origins,
        "lineage_share": {m: round(v, 4) for m, v in sorted(share.items(), key=lambda kv: -kv[1])},
        "slots": {"total": len(led)},
    }
    write_manifest(pkg, manifest, load_key(key_path) if key_path else None)
    return {"package": str(pkg), "ledger_level": level, "slots": len(led), "layers": len(lin["layers"]),
            "attribution": lin["attribution"], "lineage_share": manifest["lineage_share"],
            "warnings": lin["warnings"]}
