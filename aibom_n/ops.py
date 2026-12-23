"""Core operations: mint, diff, verify."""
from __future__ import annotations

import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import canonical, siblings
from .requant import load_recipe

from . import components, keyed

from .arch import Plan, plan as make_plan, tensor_slot_names
from .fingerprint import DEFAULT_K, DEFAULT_SEED, SCALE, exact_fp, norm_ratio, sketch, sketch_cosine
from .ledger import LEDGER_FILE, Ledger, bytes_per_slot
from .manifest import load_key, read_manifest, verify_package, write_manifest
from .slots import SlotId, Status, UnitType, make_uri
from .tensors import Checkpoint

DERIVED_BUFFER = re.compile(r"(rotary_emb\.inv_freq|\.(attn|attention)\.masked_bias|\.(attn|attention)\.bias)$")
TIED_HEAD = re.compile(r"^lm_head\.weight$")
TIED_COPY_COS = 0.95  # an explicit lm_head copy of a tied embedding: sketch cosine to the release's own embedding
MATCH = 0.80        # sketch cosine at or above: same slot (measured: requantized copies >= 0.847)
UNCERTAIN = 0.50    # between UNCERTAIN and MATCH: reported, not counted as match
NORM_TOL = 0.15     # |log(norm ratio)| allowed for a match (measured: <= 0.082 under INT4)
LOW_ENERGY = 0.10   # recorded norm below this share of its group median: near-dead slot. Lossy
                    # quantization can legitimately crush or perturb such slots (OLMoE layer 0), so
                    # they are reported, not judged ...
SWAP_IN = 0.25      # ... unless the candidate's norm reaches this share of the group median.
                    # Measured on OLMoE: INT4 asym lifts dead slots to <= 8.4%; a real neuron is ~100%.


def _is_remote(model) -> bool:
    return isinstance(model, str) and model.startswith("hf:")


def _components_of(model) -> dict | None:
    """Non-weight parts of a model directory or GGUF file (None for in-memory checkpoints)."""
    st = getattr(model, "_stream", None)
    if st is not None:                       # dev22: streamed from the hub, parts from the streamed small files
        return st.components()
    if hasattr(model, "names"):
        return None
    pth = Path(model)
    if pth.is_dir() or pth.suffix == ".gguf":
        return components.collect_path(pth)
    return None


def _open(model):
    if hasattr(model, "names"):
        return model
    if _is_remote(model):                    # dev22 (STR1): hf:owner/repo@rev, read over the network
        from .remote import open_stream
        return open_stream(model)
    from .formats import open_model
    return open_model(model)


_FLOAT_BITS = {"F64": 64, "float64": 64, "F32": 32, "float32": 32, "F16": 16, "float16": 16,
               "BF16": 16, "bfloat16": 16}


def _precision_dropped(manifest: dict, cand_dtypes: list[str]) -> bool:
    """Exact fingerprints are taken on fp32 values, so a float64 tensor cut to float32 keeps them.
    Bit identity therefore also needs the widest float type to survive (e.g. float64 parameters)."""
    def widest(dts):
        return max((_FLOAT_BITS.get(str(d).removeprefix("GGUF_"), 0) for d in dts or []), default=0)
    rec = manifest["model"].get("dtypes_core", manifest["model"].get("dtypes"))
    return widest(cand_dtypes) < widest(rec)


def _core_dtypes(ckpt) -> list[str]:
    """Stored dtypes of the weights proper: derived buffers (masks, RoPE tables) are left out, since converters
    drop them and their dtype says nothing about the weights' precision."""
    return sorted({ckpt.dtype(x) for x in ckpt.names() if not DERIVED_BUFFER.search(x)})


def fingerprint_model(ckpt, p: Plan | None = None, k: int = DEFAULT_K, seed: int = DEFAULT_SEED,
                      with_sketch: bool = True, keyed_seeds: dict | None = None, keyed_sink: list | None = None,
                      canonical_out: dict | None = None):
    """keyed_seeds {unit_type: 32-byte seed}: also compute keyed sketches (same pass) and append them to keyed_sink.
    canonical_out: when a dict is given, also compute canonical-v1 sketches (same pass) into canonical_out["sk"/"nm"]."""
    p = p or make_plan(ckpt)
    uids, fps, sks, norms, csks, cnorms = [], [], [], [], [], []
    for g in p.groups:
        m = g.matrix(ckpt)
        uids += [s.uid for s in g.slot_ids]
        fps += exact_fp(m)
        if with_sketch:
            ks = (keyed_seeds[int(g.unit_type)],) if keyed_seeds else ()
            s, n, *kk = sketch(m, seed, k, ks)
            sks.append(s)
            norms.append(n)
            if keyed_seeds:
                keyed_sink.append(kk[0])
            if canonical_out is not None:
                mc = canonical.canonical_matrix(g, m, ckpt)
                if mc is m:
                    csks.append(s)
                    cnorms.append(n)
                else:
                    cs, cn = sketch(mc, seed, k, norm32=True)
                    csks.append(cs)
                    cnorms.append(cn)
                del mc
        # free this group's matrix before the next one is built: otherwise two large tensor slots (embedding and
        # untied output head, 2.3 GB each in gpt-oss-20b) are alive at once (dev15)
        del m
    uid = np.array(uids, dtype=np.uint64)
    sk = np.concatenate(sks) if with_sketch else None
    nm = np.concatenate(norms) if with_sketch else None
    if canonical_out is not None and with_sketch:
        canonical_out["sk"] = np.concatenate(csks)
        canonical_out["nm"] = np.concatenate(cnorms)
    return p, uid, fps, sk, nm


def _weight_files(model_dir: Path, origin: str) -> dict:
    """SHA-256 of each weight file as distributed (dev20). For a GGUF file the origin hash already is that."""
    from .manifest import sha256_file as _sha
    if model_dir.is_file():
        return {model_dir.name: origin if model_dir.suffix == ".gguf" else _sha(model_dir)}
    fs = sorted(model_dir.glob("*.safetensors")) or sorted(model_dir.glob("*.gguf"))
    return {f.name: (origin if f.suffix == ".gguf" and len(fs) == 1 else _sha(f)) for f in fs}


def mint(model_dir, out: str | Path | None = None, name: str | None = None, license: str = "unknown",
         key_path: str | Path | None = None, profile: str = "generic",
         with_sketch: bool = True, derived_from: str | Path | None = None,
         derived_from_pubkey: str | None = None, with_components: bool = True,
         with_canonical: bool = True, quant_recipe: dict | str | Path | None = None,
         model_released: str | None = None) -> dict:
    """Fingerprint a checkpoint (safetensors, GPTQ, AWQ or GGUF) into a signed package.

    dev20: the manifest also records the SHA-256 of every weight file (model.files, so an OpenSSF model signature
    can be matched to the ledger file by file) and, when given, the model's release date (model.released).

    derived_from: package of the master this release was made from (e.g. a GGUF
    quantized from a signed safetensors master). The master's ref, its verify
    verdict against this release, and the match share are recorded, so the
    release is bit-verifiable itself and chained to its master.
    """
    t0 = time.time()
    if profile not in (
        "generic",
    ):
        raise ValueError(f"profile {profile!r} is not available in this build")
    remote = _is_remote(model_dir)
    if remote and not out:
        raise ValueError("an hf: model needs an output package directory")
    model_dir = model_dir if remote else Path(model_dir)
    ckpt = _open(model_dir)
    pkg = Path(out) if out else (model_dir if model_dir.is_dir() else model_dir.parent) / ".aibom"
    pkg.mkdir(parents=True, exist_ok=True)
    stream = getattr(ckpt, "_stream", None)
    if stream is not None:
        stream.file_hashes()                 # pass 1: every repository file once (weights for model.files, parts)
    origin = ckpt.origin_hash()
    p = make_plan(ckpt)
    keyed_seeds, keyed_sink, keyed_commit = None, [], None
    canon_off = canonical.norm_scheme(ckpt)["off"] if (with_sketch and with_canonical) else None
    canon = {} if (with_sketch and with_canonical and not canon_off) else None
    p, uid, fps, sk, nm = fingerprint_model(ckpt, p, with_sketch=with_sketch, keyed_seeds=keyed_seeds,
                                            keyed_sink=keyed_sink, canonical_out=canon)
    tc = time.time()
    comps = _components_of(ckpt if stream is not None else model_dir) if with_components else None
    cuids, cfps, _ = components.rows(comps) if comps else ([], [], [])
    comp_s = time.time() - tc
    n_w = len(uid)
    u_all = np.concatenate([uid, np.array(cuids, np.uint64)]) if cuids else uid
    f_all = list(fps) + cfps
    sk_all = np.concatenate([sk, np.zeros((len(cuids), sk.shape[1]), sk.dtype)]) if (sk is not None and cuids) else sk
    nm_all = np.concatenate([nm, np.zeros(len(cuids), nm.dtype)]) if (nm is not None and cuids) else nm
    skc_all = nmc_all = None
    if canon:
        skc_all = np.concatenate([canon["sk"], np.zeros((len(cuids), canon["sk"].shape[1]), canon["sk"].dtype)]) if cuids else canon["sk"]
        nmc_all = np.concatenate([canon["nm"], np.zeros(len(cuids), canon["nm"].dtype)]) if cuids else canon["nm"]
    n = len(u_all)
    led = Ledger(u_all, np.full(n, Status.ACTIVE, np.uint8), np.zeros(n, np.uint16),
                 weight_fp_b3=f_all, sketch=sk_all, norm_f16=nm_all, sketch_c=skc_all, norm_c=nmc_all).sorted()
    name = name or (f"{stream.repo}@{stream.revision_sha[:10]}" if stream is not None else model_dir.name)
    origins = [{"ref": 0, "name": name, "origin_hash": origin, "license": license}]
    derivation = None
    if derived_from:
        dm = read_manifest(derived_from)
        v = verify(ckpt, derived_from, derived_from_pubkey, precomputed=(p, uid, fps, sk, nm, canon))
        origins.append({"ref": 1, "name": dm["model"]["name"], "origin_hash": dm["model"]["origin_hash"],
                        "license": dm["model"].get("license", "unknown")})
        derivation = {"master_ref": 1, "master_origin_hash": dm["model"]["origin_hash"],
                      "master_publisher_pubkey": dm.get("publisher_pubkey"),
                      "master_package_signature_valid": v["package"]["signature_valid"],
                      "verdict_against_master": v["verdict"], "match_share_core": v.get("match_share_core"),
                      "mismatched_slots": v.get("mismatched_slots"), "low_energy_slots": v.get("low_energy_slots")}
        if v["verdict"] in ("requantized", "exact", "modified"):
            led.origin_ref[:] = 1                              # every slot traces back to the master
            led.origin_slot_uid = led.slot_uid.copy()
    led.write(pkg / LEDGER_FILE)
    if comps:
        components.write(pkg, comps)
    n_params = int(sum(np.prod(ckpt.shape(x)) for x in ckpt.names()))
    weight_files = stream.weight_files() if stream is not None else _weight_files(model_dir, origin)
    if model_released is not None:
        from datetime import datetime
        datetime.fromisoformat(str(model_released).replace("Z", "+00:00"))     # ISO 8601 date or date-time
    manifest = {
        "model": {"name": name, "license": license, "origin_hash": origin,
                  "architecture": p.architecture,
                  "config_architectures": ckpt.config.get("architectures"),
                  "dtypes": sorted({ckpt.dtype(x) for x in ckpt.names()}),
                  "dtypes_core": _core_dtypes(ckpt),
                  "n_params": n_params,
                  **({"files": weight_files} if weight_files else {}),
                  **({"released": str(model_released)} if model_released else {}),
                  **({"tie_word_embeddings": ckpt.config["tie_word_embeddings"]}
                     if isinstance(ckpt.config.get("tie_word_embeddings"), bool) else {})},
        "profile": profile,
        **({"quant_recipe": load_recipe(quant_recipe)} if quant_recipe else {}),
        "sketch": None if not with_sketch else {"alg": "rademacher-int8", "seed": DEFAULT_SEED,
                                                "k": DEFAULT_K, "scale": SCALE,
                                                **({"canonical": {"version": canonical.VERSION, **({"norm": "1+gamma"} if canonical.norm_scheme(ckpt)["offset"] else {})}} if canon else
                                                   {"canonical": {"off": canon_off}} if canon_off else {})},
        "origins": origins,
        "slots": {"total": n, **p.counts(), **({"component": len(cuids)} if cuids else {})},
        "tensor_slots": {str(k_): v_ for k_, v_ in tensor_slot_names(p).items()},
    }
    if derivation:
        manifest["derived_from"] = derivation
    if keyed_commit:
        manifest["keyed_sketch"] = keyed_commit
    if comps:
        d = components.diff({}, comps)
        manifest["components"] = {"spec": components.SPEC, "file": components.COMPONENTS_FILE, "count": len(comps),
                                  "kinds": sorted({c["kind"] for c in comps.values()}), "present": d["present"]}
    key = load_key(key_path) if key_path else None
    write_manifest(pkg, manifest, key)
    size = bytes_per_slot(pkg / LEDGER_FILE, n)
    weights = ckpt.weight_bytes() if hasattr(ckpt, "weight_bytes") else 0
    out_ = {"package": str(pkg), "slots": n, "counts": p.counts(), "origin_hash": origin,
            "ledger_bytes_per_slot": round(size["total"], 2),
            "ledger_vs_weights_pct": round(100 * (pkg / LEDGER_FILE).stat().st_size / weights, 3) if weights else None,
            "signed": key is not None, "seconds": round(time.time() - t0, 1)}
    if derivation:
        out_["derived_from"] = derivation
    if comps is not None:
        out_["components"] = {"count": len(comps), "seconds": round(comp_s, 3),
                              "present": manifest.get("components", {}).get("present")}
    if stream is not None:
        out_["stream"] = {"repo": stream.repo, "revision": stream.revision_sha, "bytes_read": stream.bytes_read,
                          "repo_bytes": stream.repo_bytes, "passes": round(stream.bytes_read / max(stream.repo_bytes, 1), 2)}
        stream.close()
    return out_


# ---------------------------------------------------------------------------- keyed sketches (SEC2)

def verify_keyed(model, pkg, keyed_dir, seeds_file=None, match: float = MATCH, norm_tol: float = NORM_TOL,
                 list_max: int | None = 25) -> dict:
    """Check a checkpoint against the issuer's keyed sketches (disclosed seeds + keyed directory).

    A slot is flagged when its keyed sketch cosine falls below `match` or its norm moved beyond `norm_tol`; near-dead
    slots (as in verify) are counted apart. The keyed files and seeds must match the commitment in the signed manifest."""
    pkg = Path(pkg)
    pkg_check = verify_package(pkg)
    manifest = read_manifest(pkg)
    commit = manifest.get("keyed_sketch")
    if not commit:
        raise ValueError("package has no keyed sketch commitment")
    k_uids, k_sk, seeds, errors = keyed.read_dir(keyed_dir, commit, seeds_file)
    led = Ledger.read(pkg / LEDGER_FILE)
    ckpt = _open(model)
    sink = []
    p, uid, fps, sk, nm = fingerprint_model(ckpt, keyed_seeds=seeds, keyed_sink=sink)
    c_sk = np.concatenate(sink)
    cand = {int(u): i for i, u in enumerate(uid)}
    lidx = led.index()
    rows = [(j, cand[int(u)], lidx[int(u)]) for j, u in enumerate(k_uids) if int(u) in cand and int(u) in lidx]
    kj = np.array([r[0] for r in rows], np.int64)
    ci = np.array([r[1] for r in rows], np.int64)
    li = np.array([r[2] for r in rows], np.int64)
    cos = sketch_cosine(k_sk[kj], c_sk[ci])
    lr = np.abs(np.log(norm_ratio(led.norm_f16[li], nm[ci])))
    ok = (cos >= match) & (lr <= norm_tol)
    rec = led.norm_f16[li].astype(np.float64)
    keys = np.array([int(k_uids[j]) >> 32 for j in kj], dtype=np.int64)
    med = np.zeros(len(kj))
    order = np.argsort(keys, kind="stable")
    for grp in np.split(order, np.flatnonzero(np.diff(keys[order])) + 1):
        med[grp] = np.median(rec[grp])
    low = ~ok & (rec < LOW_ENERGY * med) & (nm[ci].astype(np.float64) < SWAP_IN * med)
    flag = ~ok & ~low
    revoked = (led.status_flag[li] & Status.REVOKED) > 0
    flag &= ~revoked
    fl = [int(k_uids[j]) for j in kj[flag]]
    by_unit: dict[str, int] = defaultdict(int)
    for u in fl:
        by_unit[SlotId.from_uid(u).unit_type.short] += 1
    order_f = np.argsort(cos[flag])
    result = {"package": pkg_check, "commitment_ok": not errors, "errors": errors,
              "compared_slots": int(len(kj)), "keyed_matched": int((ok & ~revoked).sum()), "keyed_flagged": int(flag.sum()),
              "low_energy_slots": int(low.sum()), "flagged_by_unit": dict(by_unit),
              "keyed_cosine_min": round(float(cos.min()), 4) if len(cos) else None,
              "keyed_cosine_median": round(float(np.median(cos)), 4) if len(cos) else None}
    sel = [fl[i] for i in order_f] if list_max is None else [fl[i] for i in order_f[:list_max]]
    result["flagged"] = [str(SlotId.from_uid(u)) for u in sel]
    result["flagged_uids"] = sel if list_max is None else None
    result["verdict"] = ("invalid" if errors or not pkg_check["ok"] else ("keyed_mismatch" if fl else "keyed_match"))
    return result


# ---------------------------------------------------------------------------- diff

def diff(model_a, model_b, top: int = 15) -> dict:
    """Slot-level change map between two checkpoints of the same architecture."""
    comp = None
    a_c, b_c = _components_of(model_a), _components_of(model_b)
    if a_c is not None and b_c is not None:
        comp = components.diff(a_c, b_c)
    ca, cb = _open(model_a), _open(model_b)
    pa_, pb = make_plan(ca), make_plan(cb)
    if [(g.unit_type, g.layer, g.count) for g in pa_.groups] != [(g.unit_type, g.layer, g.count) for g in pb.groups]:
        raise ValueError("architectures differ: slot plans do not line up")
    names = tensor_slot_names(pa_)
    uids, base_e, delta_e, layers, types = [], [], [], [], []
    for ga, gb in zip(pa_.groups, pb.groups):
        ma, mb = ga.matrix(ca), gb.matrix(cb)
        if ma.shape != mb.shape:
            raise ValueError(f"shape mismatch in {ga.unit_type.name} layer {ga.layer}: {ma.shape} vs {mb.shape}")
        d = (ma.astype(np.float64) - mb.astype(np.float64))
        uids += [s.uid for s in ga.slot_ids]
        base_e.append((ma.astype(np.float64) ** 2).sum(axis=1))
        delta_e.append((d ** 2).sum(axis=1))
        layers += [ga.layer] * ga.count
        types += [ga.unit_type.short] * ga.count
    base_e, delta_e = np.concatenate(base_e), np.concatenate(delta_e)
    layers, types = np.array(layers), np.array(types)
    n = len(uids)
    changed = delta_e > 0
    total = float(delta_e.sum())
    out = {"slots": n, "changed_slots": int(changed.sum()), "changed_fraction": round(float(changed.mean()), 6)}
    if comp is not None:
        out["components"] = comp                  # non-weight parts: changed / added / removed and warnings
    if total == 0:
        out["verdict"] = "identical"
        return out
    rel = np.sqrt(delta_e / np.where(base_e > 0, base_e, 1))
    out["relative_change_total"] = float(np.sqrt(total / base_e.sum()))
    order = np.argsort(-delta_e)
    cum = np.cumsum(delta_e[order]) / total
    k90 = int(np.searchsorted(cum, 0.9) + 1)
    out["slots_for_90pct_change"] = k90
    out["slots_for_90pct_change_fraction"] = round(k90 / n, 6)
    by_layer: dict[str, float] = defaultdict(float)
    for L, e in zip(layers, delta_e):
        by_layer["global" if L == 0xFFF else str(int(L))] += float(e)
    by_layer = {k: v / total for k, v in sorted(by_layer.items(), key=lambda kv: -kv[1])}
    out["change_share_by_layer"] = {k: round(v, 4) for k, v in list(by_layer.items())[:10]}
    by_type: dict[str, float] = defaultdict(float)
    for t, e in zip(types, delta_e):
        by_type[str(t)] += float(e)
    out["change_share_by_type"] = {k: round(v / total, 4) for k, v in sorted(by_type.items(), key=lambda kv: -kv[1])}
    top_layer, top_share = next(iter(by_layer.items()))
    out["top_slots"] = []
    for i in order[:top]:
        s = SlotId.from_uid(uids[i])
        item = {"slot": str(s), "uid": int(uids[i]), "relative_change": round(float(rel[i]), 6),
                "change_share": round(float(delta_e[i] / total), 6)}
        if s.unit_type == UnitType.TENSOR:
            item["tensor"] = names.get(uids[i])
        out["top_slots"].append(item)
    n_layers = len({L for L in layers if L != 0xFFF})
    if k90 / n <= 0.01:
        out["verdict"] = "localized"
        out["finding"] = f"90% of the change sits in {k90} of {n} slots"
    elif n_layers > 2 and top_share >= 0.8:
        out["verdict"] = "localized"
        out["finding"] = f"{top_share:.0%} of the change sits in layer {top_layer}"
    else:
        out["verdict"] = "diffuse"
        out["finding"] = f"change spread over {out['changed_fraction']:.0%} of slots (training-like)"
    return out


# ---------------------------------------------------------------------------- verify

def verify(model, pkg, trusted_pubkey: str | None = None, match: float = MATCH,
           uncertain: float = UNCERTAIN, norm_tol: float = NORM_TOL, list_max: int = 25,
           precomputed=None, permutation: bool = False, perm_table: bool = False) -> dict:
    """Check a (possibly re-quantized) checkpoint against a signed package.

    permutation=True (dev19): first relabel the candidate's neurons, heads and experts to the recorded slots
    they match (permute.align), so a function-preserving re-ordering is judged as the same slots; the verdict
    then carries a _permuted suffix and result["permutation"] reports the mapping.

    Exact fingerprints prove bit identity; sketches prove each slot is still the
    recorded slot after precision changes; mismatching slots are listed.
    """
    pkg = Path(pkg)
    pkg_check = verify_package(pkg, trusted_pubkey)
    manifest = read_manifest(pkg)
    led = Ledger.read(pkg / LEDGER_FILE)
    ckpt = _open(model)
    sk_cfg = manifest.get("sketch") or {}
    k_, seed_ = sk_cfg.get("k", DEFAULT_K), sk_cfg.get("seed", DEFAULT_SEED)
    use_canon = (led.sketch is not None and led.sketch_c is not None
                 and (sk_cfg.get("canonical") or {}).get("version") == canonical.VERSION)
    canon = None
    if (precomputed is not None and (k_, seed_) == (DEFAULT_K, DEFAULT_SEED)
            and (precomputed[3] is not None or led.sketch is None)
            and (not use_canon or (len(precomputed) > 5 and precomputed[5]))):
        p, uid, fps, sk, nm = precomputed[:5]        # same fingerprints mint just computed: one read of the model
        canon = precomputed[5] if (use_canon and len(precomputed) > 5) else None
    else:
        canon = {} if use_canon else None
        p, uid, fps, sk, nm = fingerprint_model(ckpt, k=k_, seed=seed_, with_sketch=led.sketch is not None,
                                                canonical_out=canon)
    idx = led.index()
    # tensor-level slots are numbered by position inside their layer, so a dropped buffer renumbers the rest;
    # match them by tensor name against the package's record instead of by number
    rec_names = {int(k): v for k, v in manifest.get("tensor_slots", {}).items()}
    cand_names = tensor_slot_names(p)
    if rec_names and cand_names:
        by_name = {v: k for k, v in rec_names.items()}
        uid = uid.copy()
        spare = 0
        renamed = {}
        for i, u in enumerate(uid):
            name = cand_names.get(int(u))
            if name is None:
                continue
            if name in by_name:
                uid[i] = by_name[name]
            else:                                   # not recorded: park it outside the recorded numbering
                s_ = SlotId.from_uid(int(u))
                uid[i] = SlotId(s_.unit_type, s_.layer_id, s_.block_id, 0xFFFF0000 + spare).uid
                spare += 1
            renamed[int(uid[i])] = name
        cand_names = renamed
    perm = None
    if permutation:
        from . import permute
        tp = time.time()
        uid, perm = permute.align(led, np.asarray(uid, dtype=np.uint64), fps, sk, nm, canon, match, norm_tol,
                                  table=perm_table)
        perm["seconds"] = round(time.time() - tp, 3)
    cand = {int(u): i for i, u in enumerate(uid)}
    common = [u for u in cand if u in idx]
    missing = [u for u in idx if u not in cand and (u >> 60) != UnitType.COMPONENT]
    extra = [u for u in cand if u not in idx]
    # derived buffers (recomputed by every runtime, e.g. RoPE inv_freq) may be dropped by converters
    derived_missing = [u for u in missing if DERIVED_BUFFER.search(rec_names.get(u, ""))]
    derived_extra = [u for u in extra if DERIVED_BUFFER.search(cand_names.get(u, ""))]
    missing = [u for u in missing if u not in set(derived_missing)]
    extra = [u for u in extra if u not in set(derived_extra)]
    # tied output head: with tie_word_embeddings the runtime uses the input embedding as lm_head, so a release
    # that stores it once is the same structure (Qwen3-0.6B base keeps both; some FP8/NVFP4 releases drop the copy)
    tied_missing = []
    cfg_ = getattr(ckpt, "config", {}) or {}
    # whether the release ties its output head: its own config when it says so; formats that do not carry the
    # key (GGUF) fall back to the master's recorded value (manifest.model.tie_word_embeddings, dev14+)
    tie = cfg_.get("tie_word_embeddings")
    tie_from = "candidate"
    if not isinstance(tie, bool):
        tie = (manifest.get("model") or {}).get("tie_word_embeddings")
        tie_from = "master" if isinstance(tie, bool) else None
    if tie is True and any(str(n).endswith("embed_tokens.weight") for n in cand_names.values()):
        tied_missing = [u for u in missing if TIED_HEAD.search(rec_names.get(u, ""))]
        missing = [u for u in missing if u not in set(tied_missing)]
    # the reverse: the master stores the tied head once, a release (e.g. AWQ, GGUF) also stores an explicit copy.
    # It is not a new part if it is the release's own input embedding (sketch cosine >= 0.95, same norm).
    tied_extra = []
    if (tie is True and sk is not None
            and not any(TIED_HEAD.search(v) for v in rec_names.values())):
        emb = [u for u, v in cand_names.items() if str(v).endswith("embed_tokens.weight") and u in cand]
        for u in extra:
            if TIED_HEAD.search(cand_names.get(u, "")) and emb:
                a, b = cand[u], cand[emb[0]]
                c_ = float(sketch_cosine(sk[a:a + 1], sk[b:b + 1])[0])
                r_ = float(np.abs(np.log(norm_ratio(nm[b:b + 1], nm[a:a + 1])))[0])
                if c_ >= TIED_COPY_COS and r_ <= norm_tol:
                    tied_extra.append(u)
        extra = [u for u in extra if u not in set(tied_extra)]
    li = np.array([idx[u] for u in common], dtype=np.int64)
    ci = np.array([cand[u] for u in common], dtype=np.int64)
    revoked = (led.status_flag[li] & Status.REVOKED) > 0
    exact = np.array([led.weight_fp_b3[a] == fps[b] for a, b in zip(li, ci)]) if led.weight_fp_b3 else np.zeros(len(li), bool)
    result = {"package": pkg_check, "model": manifest["model"]["name"], "compared_slots": len(common),
              "derived_buffers_absent": len(derived_missing), "derived_buffers_added": len(derived_extra),
              "tied_head_absent": len(tied_missing), "tied_head_explicit": len(tied_extra),
              **({"tie_source": tie_from} if (tied_missing or tied_extra) else {}),
              "missing_slots": len(missing), "extra_slots": len(extra),
              "exact_slots": int(exact.sum()), "revoked_slots": int(revoked.sum())}
    non_exact = [common[j] for j in np.where(~exact)[0]]
    if 0 < len(non_exact) <= list_max:
        result["non_exact"] = [str(SlotId.from_uid(u)) for u in non_exact]
    if led.sketch is not None:
        cos = sketch_cosine(led.sketch[li], sk[ci])
        l_ = np.log(norm_ratio(led.norm_f16[li], nm[ci]))
        lr, d_ = np.abs(l_), 1.0 - cos                 # d_, l_: what siblings.compare looks at
        d_plain, l_plain = d_, l_
        ok_plain = exact | ((cos >= match) & (lr <= norm_tol))
        ok = ok_plain
        if canon:
            # canonical v1: the same slot after scale folding (AWQ-style) still sketches alike
            cos_c = sketch_cosine(led.sketch_c[li], canon["sk"][ci])
            l_ = np.log(norm_ratio(led.norm_c[li], canon["nm"][ci]))
            lr_c, d_ = np.abs(l_), 1.0 - cos_c
            ok = ok_plain | ((cos_c >= match) & (lr_c <= norm_tol))
            result["canonical"] = {"version": canonical.VERSION,
                                   "matched_only_canonical": int((ok & ~ok_plain & ~revoked).sum()),
                                   "cosine_min": round(float(cos_c[~revoked].min()), 4) if (~revoked).any() else None,
                                   "cosine_median": round(float(np.median(cos_c[~revoked])), 4) if (~revoked).any() else None}
            cos = np.maximum(cos, cos_c)
        rec = led.norm_f16[li].astype(np.float64)
        keys = np.array([int(u) >> 32 for u in common], dtype=np.int64)      # (unit_type, layer, block)
        med = siblings.group_median(rec, keys)
        # dev30 (SEC3): in a copy of another precision every slot loses its exact fingerprint, and the fixed rule above
        # also passes a neuron whose output was set to zero. Such a slot stands out among its siblings.
        cand_dtypes = _core_dtypes(ckpt)
        same_precision = cand_dtypes == manifest["model"].get("dtypes_core", manifest["model"].get("dtypes"))
        old_ok, altered = ok, np.zeros(len(common), bool)
        if not same_precision and len(common):
            judged = ~exact & ((keys >> 28) != UnitType.TENSOR) & ~revoked
            like, off, coarse = siblings.compare(d_, l_, keys)
            fine = judged & ~coarse
            weak = np.zeros(len(common), bool)         # a part quantization may zero: reported as near-dead, not judged
            if canon:
                rec_c = led.norm_c[li].astype(np.float64)
                # as a whole vector the slot moved no more than its siblings: the part that is off carried next to
                # nothing, and coarse quantization zeroes such parts too, so this alone is not called altered
                off &= ~(old_ok & siblings.compare(d_plain, l_plain, keys)[0])
                weak = fine & old_ok & ~like & (rec_c < LOW_ENERGY * siblings.group_median(rec_c, keys))
            ok = old_ok & ~(fine & ~like)
            altered = fine & ~ok & off & ~weak
            result["siblings"] = {"basis": "canonical" if canon else "plain", "judged_slots": int(fine.sum()),
                                  "too_coarse_slots": int((judged & coarse).sum())}
        else:
            weak = np.zeros(len(common), bool)
        low = weak | ~ok & (rec < LOW_ENERGY * med) & (nm[ci].astype(np.float64) < SWAP_IN * med)
        altered &= ~low & (cos >= uncertain)           # below that the slot is another one, not an altered one
        unc = ~ok & ~low & ~altered & (cos >= uncertain)
        bad = ~ok & ~low & ~unc
        active = ~revoked
        is_tensor = np.array([SlotId.from_uid(u).unit_type == UnitType.TENSOR for u in common])
        core = active & ~is_tensor & ~low
        share_basis = "core slots"
        if not core.any():                     # unknown architecture: only tensor-level slots exist
            core = active & ~low
            share_basis = "tensor slots (architecture not recognised)"
        result.update({
            "matched_slots": int((ok & active).sum()), "uncertain_slots": int((unc & active).sum()),
            "mismatched_slots": int((bad & active).sum()),
            "altered_slots": int((altered & active).sum()),
            "low_energy_slots": int((low & active).sum()),
            "match_share_core": round(float(ok[core].mean()), 6) if core.any() else None,
            "match_share_basis": share_basis,
            "sketch_cosine_min": round(float(cos[active].min()), 4) if active.any() else None,
            "sketch_cosine_median": round(float(np.median(cos[active])), 4) if active.any() else None,
        })
        origin = manifest["model"]["origin_hash"]
        flagged = [(common[j], float(1.0 - d_[j] if old_ok[j] else cos[j]),
                    "altered" if altered[j] else "mismatch" if bad[j] else "uncertain")
                   for j in np.where((bad | unc) & active)[0]]
        flagged.sort(key=lambda t: t[1])
        result["flagged"] = [{"uri": make_uri(origin, SlotId.from_uid(u)), "slot": str(SlotId.from_uid(u)),
                              "cosine": round(c, 4), "state": st} for u, c, st in flagged[:list_max]]
        by_layer: dict[str, int] = defaultdict(int)
        for u, _, st in flagged:
            if st != "uncertain":
                by_layer[str(SlotId.from_uid(u).layer_id)] += 1
        result["mismatch_by_layer"] = dict(sorted(by_layer.items(), key=lambda kv: -kv[1]))
        share = result["match_share_core"] or 0.0
        result["candidate_dtypes"] = cand_dtypes
        if result["exact_slots"] == len(common) and not missing and not extra:
            # fingerprints are taken on fp32 values; a float64 tensor cut to float32 keeps them,
            # so bit identity also needs the stored precision to be unchanged
            verdict = "exact" if not _precision_dropped(manifest, cand_dtypes) else "requantized"
        elif missing or extra:
            verdict = "structure_changed"
        elif share >= 0.99 and result["mismatched_slots"] == 0:
            # every slot is still the recorded slot; precision decides how to read the bit differences
            verdict = "modified" if same_precision else "requantized"
        elif share <= 0.01:
            verdict = "unrelated"
        else:
            verdict = "partially_foreign"
        result["verdict"] = verdict
    else:
        dropped = _precision_dropped(manifest, _core_dtypes(ckpt))
        all_exact = result["exact_slots"] == len(common) and not missing and not extra
        result["verdict"] = ("requantized" if dropped else "exact") if all_exact else "modified"
    if perm is not None:
        perm["adopted"] = bool(perm["slots_moved"] > 0 and result["verdict"] in ("exact", "requantized", "modified"))
        if perm["adopted"]:
            result["verdict"] += "_permuted"
        result["permutation"] = perm
    rec_comps = components.read(pkg)
    tc = time.time()
    cand_comps = _components_of(ckpt if getattr(ckpt, "_stream", None) is not None else model) if rec_comps is not None else None
    if cand_comps is not None:
        cd = components.diff(rec_comps, cand_comps)
        result["components"] = {**cd, "verdict": "same" if not (cd["changed"] or cd["added"] or cd["removed"]) else "changed",
                                "seconds": round(time.time() - tc, 3)}
    return result
