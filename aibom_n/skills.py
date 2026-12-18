"""Skill cards: function annotations on slots, imported from a neuron map (gmauto export).

A skill card names one function pool (e.g. "closing parenthesis, layer 15") and the slots that
carry it. Cards live inside a package (`skills/<id>.skill.json`) next to the per-slot map
(`annotations/gm_annotations.parquet`) and are pinned by the package signature like every
other file, so a card cannot be swapped without breaking the signature.

Import checks, before anything is written:
  * the map's own file hashes (gm_meta.json files_sha256) match the files given;
  * every pool member and every annotated slot exists in the package ledger;
  * every (unit type, layer) the map measured has exactly the package's unit count for that layer
    (addresses alone do not tie a map to a model: a narrower model's addresses all exist in a wider one);
  * optionally, the weight files the map was measured on (gm_meta weights_sha256)
    are byte-identical to the model directory given, and that directory is the package's model
    (same origin_hash). Cards record the strength of the tie in source.binding.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

from .ledger import LEDGER_FILE, Ledger
from .manifest import load_key, read_manifest, verify_package, write_manifest
from .slots import SlotId, make_uri

CARD_SPEC = "aibom-n skill card 0.2"
SKILL_DIR = "skills"
ANNOT_DIR = "annotations"
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def _sha_file(p: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def card_id(pool_id: str) -> str:
    return _SAFE.sub("_", pool_id).strip("_") or "skill"


def import_gm(gm_dir, pkg, key_path=None, model_dir=None, only_confirmed: bool = False,
              uris: bool = True) -> dict:
    """Turn a gmauto `aibom-n/` export into signed skill cards inside `pkg`."""
    gm_dir, pkg = Path(gm_dir), Path(pkg)
    meta = json.loads((gm_dir / "gm_meta.json").read_text(encoding="utf-8"))
    pools = json.loads((gm_dir / "gm_pools.json").read_text(encoding="utf-8"))["pools"]
    bad = [f for f, h in meta.get("files_sha256", {}).items()
           if not (gm_dir / f).exists() or _sha_file(gm_dir / f) != h]
    if bad:
        raise ValueError("map files do not match gm_meta.json: " + ", ".join(bad))
    if not verify_package(pkg)["files_ok"]:
        raise ValueError("package files do not match its manifest; refusing to add cards")
    manifest = read_manifest(pkg)
    led = Ledger.read(pkg / LEDGER_FILE)
    idx = led.index()

    weights = {"checked": False}
    if model_dir is not None:
        exp = {w["file"]: w["sha256"] for w in meta.get("model", {}).get("weights_sha256", [])}
        if not exp:
            raise ValueError("gm_meta.json records no weight hashes; cannot tie the map to this model")
        got = {f: _sha_file(Path(model_dir) / f) for f in exp if (Path(model_dir) / f).exists()}
        miss = sorted(set(exp) - set(got))
        diff = sorted(f for f in got if got[f] != exp[f])
        if miss or diff:
            raise ValueError(f"model weights differ from the ones the map was measured on: "
                             f"missing {miss}, different {diff}")
        from .formats import open_model
        if open_model(model_dir).origin_hash() != manifest["model"]["origin_hash"]:
            raise ValueError("the model directory is not the model this package was minted from (origin_hash differs)")
        weights = {"checked": True, "files": len(exp)}

    annot = gm_dir / "gm_annotations.parquet"
    n_annot = 0
    if annot.exists():
        import pyarrow.parquet as pq
        su = pq.read_table(annot, columns=["slot_uid"]).column("slot_uid").to_numpy()
        absent = [int(u) for u in su if int(u) not in idx]
        if absent:
            raise ValueError(f"{len(absent)} annotated slots are not in the package ledger, "
                             f"e.g. {SlotId.from_uid(absent[0])}")
        n_annot = len(su)
        # each layer the map measured must match the package's unit count for that layer: a smaller model of the
        # same family has every annotated address too, so addresses alone do not tie a map to a model
        import numpy as np
        key = lambda a: (np.asarray(a, dtype=np.uint64) >> np.uint64(48)).astype(np.int64)      # unit_type<<12 | layer
        types = set((key(su) >> 12).tolist())
        lk = key(led.slot_uid); lk = lk[np.isin(lk >> 12, list(types))]
        ca, cl = dict(zip(*np.unique(key(su), return_counts=True))), dict(zip(*np.unique(lk, return_counts=True)))
        diff = sorted(k for k in ca if ca[k] != cl.get(k, 0))          # every layer the map measured must be covered whole
        if diff:
            k0 = int(diff[0])
            raise ValueError(f"the map does not cover this package's units (unit type {k0 >> 12}, layer {k0 & 0xFFF}: "
                             f"map {ca.get(k0, 0)}, package {cl.get(k0, 0)}); it was measured on a different model")

    origin = manifest["model"]["origin_hash"]
    gm_meta_sha = _sha_file(gm_dir / "gm_meta.json")
    cards, skipped = [], []
    for p in pools:
        if only_confirmed and p.get("status") != "confirmed":
            skipped.append(p["pool_id"])
            continue
        members = [int(u) for u in p["members_slot_uid"]]
        absent = [u for u in members if u not in idx]
        if absent:
            raise ValueError(f"pool {p['pool_id']}: {len(absent)} members are not in the package ledger, "
                             f"e.g. {SlotId.from_uid(absent[0])}")
        card = {
            "spec": CARD_SPEC,
            "skill_id": card_id(p["pool_id"]),
            "function": p.get("function"),
            "layer": p.get("layer"),
            "status": p.get("status", "candidate"),
            "evidence": p.get("evidence"),
            "model": {"name": manifest["model"]["name"], "origin_hash": origin},
            "source": {"tool": f"gmauto {meta.get('gmauto', '?')}", "map_spec": meta.get("spec"),
                       "model_repo": meta.get("model", {}).get("repo"),
                       "model_revision": meta.get("model", {}).get("revision"),
                       "gm_meta_sha256": gm_meta_sha, "weights_checked": weights["checked"],
                       # how firmly the map is tied to this model: weights = same files + same origin_hash;
                       # layer_counts = every measured layer matches the package unit for unit; addresses = members exist
                       "binding": "weights" if weights["checked"] else ("layer_counts" if n_annot else "addresses")},
            "units_ref": {"count": len(members), "slot_uids": members},
        }
        if uris:
            card["units_ref"]["uris"] = [make_uri(origin, SlotId.from_uid(u)) for u in members]
        cards.append(card)

    (pkg / SKILL_DIR).mkdir(exist_ok=True)
    for c in cards:
        (pkg / SKILL_DIR / f"{c['skill_id']}.skill.json").write_text(json.dumps(c, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    copied = []
    (pkg / ANNOT_DIR).mkdir(exist_ok=True)
    for f in ("gm_annotations.parquet", "gm_pools.json", "gm_meta.json", "gm_wiring.parquet"):
        if (gm_dir / f).exists():
            shutil.copy2(gm_dir / f, pkg / ANNOT_DIR / f)
            copied.append(f)
    manifest["skills"] = {"spec": CARD_SPEC, "cards": len(cards),
                          "confirmed": sum(c["status"] == "confirmed" for c in cards),
                          "annotated_slots": n_annot, "source_gm_meta_sha256": gm_meta_sha,
                          "weights_checked": weights["checked"]}
    write_manifest(pkg, manifest, load_key(key_path) if key_path else None)
    return {"package": str(pkg), "cards": len(cards), "skipped": skipped,
            "confirmed": manifest["skills"]["confirmed"], "annotated_slots": n_annot,
            "annotation_files": copied, "weights": weights, "signed": key_path is not None}


def list_cards(pkg) -> list[dict]:
    d = Path(pkg) / SKILL_DIR
    out = []
    for f in sorted(d.glob("*.skill.json")) if d.exists() else []:
        c = json.loads(f.read_text(encoding="utf-8"))
        out.append({"skill_id": c["skill_id"], "function": c.get("function"), "layer": c.get("layer"),
                    "status": c.get("status"), "slots": c["units_ref"]["count"], "file": str(f)})
    return out
