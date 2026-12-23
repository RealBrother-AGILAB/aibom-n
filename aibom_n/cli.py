"""aibom-n command line."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__

PROFILES = ["generic"]


def _kv(items: list[str] | None) -> dict[str, str]:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"expected NAME=VALUE, got {it!r}")
        k, v = it.split("=", 1)
        out[k] = v
    return out


def _print(obj: dict, as_json: bool, lines: list[str]) -> None:
    if as_json:
        print(json.dumps(obj, indent=2, ensure_ascii=False))
    else:
        print("\n".join(lines))


def _ask_new_passphrase() -> bytes:
    import getpass
    import os
    env = os.environ.get("AIBOM_N_KEY_PASSPHRASE")
    if env:
        return env.encode()
    while True:
        p1 = getpass.getpass("new passphrase (at least 12 characters): ")
        if len(p1) < 12:
            print("too short")
            continue
        if getpass.getpass("repeat passphrase: ") == p1:
            return p1.encode()
        print("the two entries differ")


def cmd_keygen(a):
    from .manifest import generate_key
    if Path(a.keyfile).exists():
        sys.exit(f"{a.keyfile} already exists; not overwriting a key")
    pub = generate_key(a.keyfile, _ask_new_passphrase() if a.passphrase else None)
    enc = " (encrypted with your passphrase)" if a.passphrase else ""
    print(f"private key written to {a.keyfile}{enc} (keep it secret)\npublic key (Ed25519): {pub}")


def cmd_resign(a):
    from .manifest import load_key
    from .resign import ResignError, resign
    try:
        r = resign(a.package, a.out, load_key(a.key), expect_old_pubkey=a.expect_old_pubkey,
                   rekey_from=a.rekey_from)
    except ResignError as e:
        sys.exit(f"not re-signed: {e}")
    if a.json:
        print(json.dumps(r, indent=2))
    else:
        print(f"re-signed   {r['package']}\nold key     {r['old_pubkey']}\nnew key     {r['new_pubkey']}\n"
              f"manifest    {r['old_manifest_sha256'][:16]}… -> {r['new_manifest_sha256'][:16]}…\n"
              "enter the new package in the transparency log again (log-append)")


def cmd_rotation_cosign(a):
    from .manifest import load_key
    from .resign import ResignError, rotation_cosign
    stmt = json.loads(Path(a.statement).read_text(encoding="utf-8"))
    try:
        out = rotation_cosign(stmt, load_key(a.key))
    except ResignError as e:
        sys.exit(str(e))
    Path(a.statement).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(f"countersigned by the old key: {a.statement}")


def cmd_rotation_verify(a):
    from .resign import rotation_verify
    r = rotation_verify(json.loads(Path(a.statement).read_text(encoding="utf-8")))
    print(json.dumps(r, indent=2) if a.json else
          f"key rotation  {'OK' if r['ok'] else 'NOT VALID'}\nnew key signature {r['new_signature_valid']}, "
          f"old key signature {r['old_signature_valid']}, packages {r['packages']}")
    sys.exit(0 if r["ok"] else 2)


def _recipe_from(a):
    if a.recipe:
        return a.recipe
    if a.ledger:
        from .manifest import read_manifest, verify_package
        chk = verify_package(a.ledger, a.pubkey)
        if not chk["ok"]:
            sys.exit(f"ledger {a.ledger} does not verify against the given key")
        rec = read_manifest(a.ledger).get("quant_recipe")
        if not rec:
            sys.exit(f"ledger {a.ledger} records no quantization recipe")
        return rec
    sys.exit("give --recipe FILE or --ledger PKG --pubkey HEX")


def cmd_requant_build(a):
    from .requant import build
    r = build(a.master, _recipe_from(a), a.llama_cpp, a.out, a.tmp, a.imatrix)
    print(json.dumps(r, indent=2) if a.json else f"rebuilt {a.out}: {r}")


def cmd_oms_check(a):
    from .oms import oms_check
    r = oms_check(a.signature, a.package, a.pubkey, a.model, a.oms_key, a.oms_cert)
    if a.json:
        print(json.dumps(r, indent=2))
    else:
        s = r["oms_signature"]
        lines = [f"verdict   {r['verdict'].upper()}",
                 f"ledger    {r['model']}: signature {'valid' if r['ledger_signature'].get('signature_valid') else 'INVALID'}"
                 + ("" if r["ledger_signature"].get("trusted_key") is not False else " (UNTRUSTED KEY)"),
                 "oms sig   " + ("not checked" + (f" ({s['error']})" if s.get("error") else "") if not s["checked"]
                                 else f"{'valid' if s['valid'] else 'INVALID'} ({s['method']})"
                                 + (f": {s['error']}" if s.get("error") else "")),
                 f"files     {r['oms']['files_signed']} signed; {len(r['unledgered_signed_files'])} signed but not in the ledger"]
        w = r.get("weights_by_origin_hash")
        if w:
            lines.append("weights   " + (f"origin hash {'matches' if w['match'] else 'DIFFERS'} ({', '.join(w['files'])})"
                                         if w.get("checked") else "origin hash not checked (no model directory)"))
        for p in r["problems"]:
            lines.append(f"PROBLEM   {p['file']}: {p['issue']}")
        print("\n".join(lines))
    sys.exit(0 if r["verdict"] == "consistent" else 3)


def cmd_requant_check(a):
    from .requant import RecipeError, check
    try:
        r = check(a.release, a.master, _recipe_from(a), a.llama_cpp, a.tmp, a.imatrix)
    except RecipeError as e:
        sys.exit(f"cannot check: {e}")
    if a.json:
        print(json.dumps(r, indent=2))
    else:
        s = r["slots"]
        lines = [f"verdict   {r['verdict'].upper()}",
                 f"recipe    {r['recipe']['tool']} {r['recipe']['commit'][:12]}, {r['recipe']['outtype']} -> "
                 f"{r['recipe']['qtype']}, {r['recipe']['threads']} threads",
                 f"compared  {r['tensors_compared']} tensors, {r['blocks_compared']:,} blocks; "
                 f"differing {r['blocks_differing']:,} blocks ({r['bytes_differing']:,} bytes)"]
        if r["verdict"] != "reproduced":
            lines.append(f"slots     {len(s['exact'])} exactly located"
                         + (f": {', '.join(s['exact'][:12])}{' …' if len(s['exact']) > 12 else ''}" if s["exact"] else ""))
            if s["column_ranges_total"]:
                lines.append(f"columns   {s['column_ranges_total']} differing column blocks in down/o projections")
            if s["whole_tensors"]:
                lines.append(f"tensors   {', '.join(s['whole_tensors'][:8])}")
            for k in ("only_in_release", "only_in_rebuilt", "type_or_shape_differs"):
                if r[k]:
                    lines.append(f"{k.replace('_', ' ')}: {len(r[k])}")
        print("\n".join(lines))
    sys.exit(0 if r["verdict"] == "reproduced" else 3)


def cmd_mint(a):
    from .ops import mint
    kw = {}
    r = mint(a.model, a.out, a.name, a.license, a.key, a.profile, with_sketch=not a.no_sketch,
             derived_from=a.derived_from, derived_from_pubkey=a.derived_from_pubkey,
             quant_recipe=a.quant_recipe, model_released=a.model_released, **kw)
    extra = []
    if r.get("derived_from"):
        d = r["derived_from"]
        extra = [f"master    {d['master_origin_hash'][:32]}: {d['verdict_against_master']}, "
                 f"core match {d['match_share_core']}, signature {'valid' if d['master_package_signature_valid'] else 'INVALID'}"]
    _print(r, a.json, extra + [
        f"package   {r['package']}",
        f"slots     {r['slots']:,}  {r['counts']}",
        f"origin    {r['origin_hash'][:32]}",
        f"ledger    {r['ledger_bytes_per_slot']} B/slot ({r['ledger_vs_weights_pct']}% of weights)",
        f"signed    {'yes' if r['signed'] else 'NO (pass --key)'}   time {r['seconds']} s",
    ])


def cmd_verify_keyed(a):
    from .ops import verify_keyed
    r = verify_keyed(a.model, a.package, a.keyed_dir, a.seeds)
    lines = [f"verdict   {r['verdict'].upper()}", f"compared  {r['compared_slots']:,} slots, keyed flagged {r['keyed_flagged']:,}"
             f" (near-dead {r['low_energy_slots']:,})", f"cosine    min {r['keyed_cosine_min']}  median {r['keyed_cosine_median']}"]
    lines += [f"error     {e}" for e in r["errors"]] + [f"flagged   {x}" for x in r["flagged"]]
    _print(r, a.json, lines)
    if r["verdict"] != "keyed_match":
        raise SystemExit(1)


def cmd_log_append(a):
    from .translog import append
    r = append(a.log, a.package, a.log_key)
    _print(r, a.json, [f"logged    index {r['index']} of {r['size']}  root {r['root'][:32]}"])


def cmd_log_verify(a):
    from .translog import verify
    rot = [json.loads(Path(f).read_text(encoding="utf-8")) for f in (a.rotation or [])]
    r = verify(a.package, a.log_pubkey, a.log, rotations=rot)
    lines = [f"log       {'OK' if r['ok'] else 'REJECTED'}"] + [f"error     {e}" for e in r["errors"]]
    if "issuer_conflict" in r:
        lines.append(f"issuers   {len(r['issuers_of_origin'])} for this origin; first issuer: "
                     f"{'this package' if r['is_first_issuer'] else r['first_issuer']}")
        if "issuer_conflict_explained" in r:
            lines.append("rotation  " + ("issuer change covered by key-rotation statements signed by both keys"
                                         if r["issuer_conflict_explained"] else
                                         "issuer change NOT covered by the given rotation statements"))
    _print(r, a.json, lines)
    if not r["ok"]:
        raise SystemExit(1)


def cmd_log_lookup(a):
    from .translog import lookup
    r = lookup(a.log, a.origin)
    _print({"entries": r}, a.json, [f"{e['index']:>6}  {e['time']}  issuer {str(e['issuer_pubkey'])[:16]}  {e['model']}"
                                    for e in r] or ["no entries"])


def cmd_invariant(a):
    from .formats import open_model
    from .invariant import (THRESHOLD, THRESHOLD_V2, distance, from_json, invariant_fingerprint,
                            invariant_fingerprint_v2, to_json)
    fpf = invariant_fingerprint_v2 if a.v2 else invariant_fingerprint
    if a.threshold is None:
        a.threshold = THRESHOLD_V2 if a.v2 else THRESHOLD
    def load(x):
        p = Path(x)
        return from_json(json.loads(p.read_text(encoding="utf-8"))) if p.suffix == ".json" else fpf(open_model(p))
    fa = load(a.a)
    if a.out:
        Path(a.out).write_text(json.dumps(to_json(fa)), encoding="utf-8", newline="\n")
    if a.b:
        r = distance(fa, load(a.b), detail=True)
        r.pop("per_matrix")
        r["threshold"] = a.threshold
        r["same_weights"] = r["distance"] <= a.threshold
        _print(r, a.json, [f"distance  {r['distance']:.3g} over {r['compared']} matrices (threshold {a.threshold})",
                           f"verdict   {'SAME WEIGHTS (up to rotation / permutation)' if r['same_weights'] else 'DIFFERENT'}"])


def cmd_rekor_verify(a):
    from . import rekor
    pub = Path(a.pubkey).read_bytes() if a.pubkey else rekor.public_key(a.base)
    if a.log_index is not None:
        u, e = rekor.get_entry(a.base, log_index=a.log_index)
        r = rekor.verify_entry(u, e, pub)
    else:
        r = rekor.verify_package(a.package, pub)
    _print(r, a.json, [f"rekor     {'OK' if r['ok'] else 'REJECTED'}  index {r['log_index']}  tree {r['tree_size']}"]
           + [f"error     {e}" for e in r["errors"]])
    if not r["ok"]:
        raise SystemExit(1)


def cmd_rekor_submit(a):
    from . import rekor
    if not a.yes:
        print("A Rekor entry is public and permanent: it publishes the SHA-256 of manifest.json, your signature over it"
              "\nand your issuer public key (with --kind rekord, the manifest itself). Re-run with --yes to submit.")
        raise SystemExit(2)
    r = rekor.submit(a.package, a.key, a.base, confirm=True, kind=a.kind)
    _print(r, a.json, [f"rekor     entered: uuid {r['uuid'][:24]}…  index {r['log_index']}"])


def cmd_diff(a):
    from .ops import diff
    r = diff(a.a, a.b, a.top)
    lines = [f"verdict   {r['verdict'].upper()}", f"changed   {r['changed_slots']:,} of {r['slots']:,} slots"]
    if r["verdict"] != "identical":
        lines += [f"finding   {r['finding']}",
                  f"total relative change {r['relative_change_total']:.3e}",
                  "by layer  " + ", ".join(f"L{k}: {v:.1%}" for k, v in list(r["change_share_by_layer"].items())[:6]),
                  "by type   " + ", ".join(f"{k}: {v:.1%}" for k, v in r["change_share_by_type"].items()),
                  "top slots:"]
        lines += [f"  {t['slot']:<24} rel {t['relative_change']:.3e}  share {t['change_share']:.2%}"
                  + (f"  ({t['tensor']})" if t.get("tensor") else "") for t in r["top_slots"][:a.top]]
    _print(r, a.json, lines)


def cmd_verify(a):
    from .ops import verify
    kw = {}
    r = verify(a.model, a.package, a.pubkey, match=a.threshold, permutation=a.permutation,
               perm_table=bool(a.perm_out), **kw)
    if a.perm_out and "permutation" in r:
        Path(a.perm_out).write_text(json.dumps(r["permutation"].pop("table"), indent=0), encoding="utf-8", newline="\n")
    pk = r["package"]
    sig = ("valid" if pk["signature_valid"] else "INVALID") if pk["signed"] else "unsigned"
    if pk["trusted_key"] is False:
        sig += " (NOT the trusted key)"
    lines = [f"verdict   {r['verdict'].upper()}",
             f"package   signature {sig}; files {'ok' if pk['files_ok'] else 'TAMPERED: ' + '; '.join(pk['file_errors'])}",
             f"slots     {r['compared_slots']:,} compared, {r['exact_slots']:,} bit-exact"]
    if "permutation" in r:
        pm = r["permutation"]
        kinds = ", ".join(f"{k} {v['moved']:,}/{v['slots']:,}" for k, v in pm["by_kind"].items())
        lines.append(f"permute   {'adopted' if pm['adopted'] else 'not adopted'}: moved {kinds}"
                     + (f"; sketch-stage p max {pm['p_value_max']:.2e}" if pm.get("p_value_max") is not None else ""))
    if "matched_slots" in r:
        lines += [f"          {r['matched_slots']:,} matched, {r['uncertain_slots']:,} uncertain, "
                  f"{r['mismatched_slots']:,} mismatched (sketch cos min {r['sketch_cosine_min']}, "
                  f"median {r['sketch_cosine_median']})"]
        if r.get("canonical") and r["canonical"]["matched_only_canonical"]:
            cn = r["canonical"]
            lines.append(f"          {cn['matched_only_canonical']:,} matched only in canonical form (scale folding, "
                         f"canonical cos min {cn['cosine_min']}, median {cn['cosine_median']})")
        if r.get("low_energy_slots"):
            lines.append(f"          {r['low_energy_slots']:,} near-dead slots changed by quantization (not judged)")
        if r.get("altered_slots"):
            lines.append(f"          {r['altered_slots']:,} of the mismatched are altered: still the recorded slot in part, but off "
                         "while the rest of the layer is fine (a part switched off, rescaled or replaced)")
        if r["uncertain_slots"]:
            lines.append("          uncertain slots cannot be settled from the ledger: compare them with the base weights")
        if (r.get("siblings") or {}).get("too_coarse_slots"):
            lines.append(f"          {r['siblings']['too_coarse_slots']:,} slots are quantized too coarsely to tell a switched-off "
                         "part from quantization")
        if r["flagged"]:
            lines.append("flagged:")
            lines += [f"  {f['state']:<9} {f['slot']:<24} cos {f['cosine']:+.3f}" for f in r["flagged"][:10]]
            more = r["mismatched_slots"] + r["uncertain_slots"] - min(10, len(r["flagged"]))
            if more > 0:
                lines.append(f"  ... {more:,} more (use --json for the list)")
            if r["mismatch_by_layer"]:
                lines.append("mismatches by layer: " + ", ".join(f"L{k}: {v}" for k, v in list(r["mismatch_by_layer"].items())[:8]))
    if r.get("components"):
        c = r["components"]
        moved = c["changed"] + c["added"] + c["removed"]
        lines.append(f"parts     {c['verdict']}" + (f": {', '.join(moved)}" if moved else f" ({len(c['same'])} components)")
                     + (f"  WARN {' '.join(c['warnings'])}" if c["warnings"] else ""))
    if r.get("non_exact"):
        lines.append("not bit-exact: " + ", ".join(r["non_exact"]))
    if r.get("tied_head_explicit"):
        src = " — tie flag from the master ledger" if r.get("tie_source") == "master" else ""
        lines.append("head      explicit copy of the tied output head (same as this release's embedding; not a new part)" + src)
    if r["missing_slots"] or r["extra_slots"]:
        lines.append(f"structure {r['missing_slots']} slots missing, {r['extra_slots']} unexpected")
    _print(r, a.json, lines)
    if a.strict and r["verdict"].removesuffix("_permuted") not in ("exact", "requantized"):
        sys.exit(2)


def cmd_from_mergekit(a):
    from .mergekit import from_mergekit
    r = from_mergekit(a.config, a.out, a.model, _kv(a.source), _kv(a.license), a.num_layers, a.name, a.key)
    lines = [f"package   {r['package']}  ({r['ledger_level']}-level ledger, {r['slots']:,} rows, {r['layers']} layers)",
             f"attribution {r['attribution']}", "lineage share:"]
    lines += [f"  {v:6.1%}  {k}" for k, v in r["lineage_share"].items()]
    lines += [f"warning   {w}" for w in r["warnings"]]
    _print(r, a.json, lines)


def cmd_export(a):
    from .report import cyclonedx, spdx3
    if a.format == "spdx3":
        bom, label = spdx3(a.package, base_url=a.base_url), "SPDX 3.0.1 (JSON-LD)"
    else:
        bom, label = cyclonedx(a.package, spec_version=a.spec_version, base_url=a.base_url), f"CycloneDX {a.spec_version}"
    text = json.dumps(bom, indent=2, ensure_ascii=False)
    if a.output:
        Path(a.output).write_text(text, encoding="utf-8", newline="\n")
        print(f"{label} written to {a.output}")
    else:
        print(text)


def cmd_audit(a):
    from .manifest import verify_package
    from .report import lineage
    out = {"tier1_package": verify_package(a.package, a.pubkey)}
    if a.model:
        from .ops import verify
        v = verify(a.model, a.package, a.pubkey)
        out["tier1_exact"] = {"exact_slots": v["exact_slots"], "compared_slots": v["compared_slots"],
                              "verdict": "intact" if v["verdict"] == "exact" else "weights differ from master"}
        out["tier2_serving"] = {k: v.get(k) for k in ("verdict", "matched_slots", "uncertain_slots",
                                                       "mismatched_slots", "mismatch_by_layer")}
    out["tier3_lineage"] = lineage(a.package)
    t1 = out["tier1_package"]
    lines = [f"Tier 1  package {'OK' if t1['ok'] else 'FAIL'}"
             + ("" if t1["ok"] else f" ({'; '.join(t1['file_errors']) or 'bad signature'})")]
    if "tier1_exact" in out:
        e = out["tier1_exact"]
        lines.append(f"        weights {e['verdict']} ({e['exact_slots']:,}/{e['compared_slots']:,} bit-exact)")
        t2 = out["tier2_serving"]
        lines.append(f"Tier 2  {t2['verdict']}: {t2['matched_slots']:,} matched, {t2['mismatched_slots']:,} mismatched")
    t3 = out["tier3_lineage"]
    lines.append(f"Tier 3  {t3['slots']:,} {t3['ledger_level']}s; licences: {', '.join(t3['licenses'])}")
    lines += [f"        {o['slot_share']:6.1%}  {o['name']} [{o['license']}]" for o in t3["by_origin"]]
    _print(out, a.json, lines)


def plan_summary(ck) -> dict:
    """Slot layout of a checkpoint (local or header-only): kinds, per (kind, layer, block) counts, canonical scheme."""
    from collections import Counter
    from .arch import plan
    from .canonical import norm_scheme
    p = plan(ck)
    per = Counter()
    for g in p.groups:
        for s in g.slot_ids:
            per[(g.unit_type.short, s.layer_id, s.block_id)] += 1
    layers = Counter()
    for (k, ly, _), n in per.items():
        layers[(k, ly)] += n
    sch = norm_scheme(ck)
    return {"architecture": p.architecture, "counts": p.counts(), "slots": sum(p.counts().values()),
            "per_kind_layer": {f"{k}/L{ly}": n for (k, ly), n in sorted(layers.items())},
            "experts_per_layer": {f"L{ly}": len({b for (k, l2, b) in per if k == "ffn" and l2 == ly and b != 0xFFFF})
                                  for ly in sorted({l2 for (k, l2, b) in per if k == "ffn"})},
            "canonical": {"off": sch["off"]} if sch["off"] else {"norm": "1+gamma" if sch["offset"] else "gamma",
                                                                    "ffn_norm": sch["ffn_norm"]}}


def cmd_plan(a):
    if a.model.startswith("hf:"):
        from .remote import open_headers
        ck = open_headers(a.model)
    else:
        from .formats import open_model
        ck = open_model(a.model)
    r = plan_summary(ck)
    if a.json:
        print(json.dumps(r, indent=2))
        return
    lines = [f"arch      {r['architecture']}", f"slots     {r['slots']:,} "
             + "(" + ", ".join(f"{k} {v:,}" for k, v in r["counts"].items()) + ")",
             "canonical " + (f"off: {r['canonical']['off']}" if "off" in r["canonical"]
                             else f"norm {r['canonical']['norm']}, ffn norm {r['canonical']['ffn_norm']}")]
    ex = {v for v in r["experts_per_layer"].values()}
    if ex and ex != {0}:
        lines.append(f"experts   {sorted(ex)} per layer")
    print("\n".join(lines))


def cmd_inspect(a):
    from .ledger import LEDGER_FILE, Ledger
    from .manifest import read_manifest
    from .slots import SlotId, make_uri, parse_uri
    m = read_manifest(a.package)
    led = Ledger.read(Path(a.package) / LEDGER_FILE)
    if a.slot:
        uid = parse_uri(a.slot)[1].uid if a.slot.startswith("aibom://") else int(a.slot, 0)
        i = led.index().get(uid)
        if i is None:
            raise SystemExit("slot not in ledger")
        row = {"slot": str(SlotId.from_uid(uid)), "uid": uid,
               "status_flag": int(led.status_flag[i]), "origin_ref": int(led.origin_ref[i])}
        if m["model"].get("origin_hash"):
            row["uri"] = make_uri(m["model"]["origin_hash"], SlotId.from_uid(uid))
        if led.origin_slot_uid is not None:
            row["origin_slot"] = str(SlotId.from_uid(int(led.origin_slot_uid[i])))
        if led.weight_fp_b3:
            row["weight_fp_b3"] = led.weight_fp_b3[i].hex()
        print(json.dumps(row, indent=2))
    else:
        print(json.dumps({k: m.get(k) for k in ("spec", "model", "profile", "slots", "origins", "publisher_pubkey")},
                         indent=2, ensure_ascii=False))


def cmd_components(a):
    from .components import diff, load_any
    r = diff(load_any(a.a), load_any(a.b), a.only.split(",") if a.only else None)
    lines = [f"changed   {', '.join(r['changed']) or '-'}", f"added     {', '.join(r['added']) or '-'}",
             f"removed   {', '.join(r['removed']) or '-'}", f"same      {len(r['same'])}",
             f"warnings  {' '.join(r['warnings']) or 'none'}"]
    if r["outside"]:
        lines.append("outside   " + ", ".join(f"{k} {v}" for k, v in r["outside"].items()) + "  (not compared: --only)")
    _print(r, a.json, lines)
    if a.strict and r["warnings"]:
        sys.exit(2)


def cmd_skills_import(a):
    from .skills import import_gm
    r = import_gm(a.gm_dir, a.package, a.key, a.model, a.only_confirmed)
    _print(r, a.json, [f"cards     {r['cards']} skill cards ({r['confirmed']} confirmed) -> {r['package']}/skills/",
                       f"map       {r['annotated_slots']:,} annotated slots, files: {', '.join(r['annotation_files'])}",
                       f"weights   {'match the map' if r['weights']['checked'] else 'not checked (pass --model)'}",
                       f"signed    {'yes' if r['signed'] else 'NO (pass --key)'}"])


def cmd_skills_list(a):
    from .skills import list_cards
    cards = list_cards(a.package)
    _print({"cards": cards}, a.json, [f"{c['skill_id']:<32} {c['status']:<9} L{c['layer']}  {c['slots']:>5} slots  {c['function']}"
                                      for c in cards] or ["no skill cards in this package"])




def _safe_console() -> None:
    """Escape characters the console code page lacks (e.g. cp949 on Korean Windows) instead of failing."""
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(errors="backslashreplace")


def main(argv=None):
    _safe_console()
    ap = argparse.ArgumentParser(prog="aibom-n", description="AIBOM-N: slot-level AI bill of materials")
    ap.add_argument("--version", action="version", version=f"aibom-n {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("keygen", help="create an Ed25519 publisher key")
    s.add_argument("keyfile")
    s.add_argument("--passphrase", action="store_true", help="encrypt the key file with a passphrase (asked twice)")
    s.set_defaults(fn=cmd_keygen)

    s = sub.add_parser("resign", help="copy a package and sign it with a new publisher key (ledger unchanged)")
    s.add_argument("package")
    s.add_argument("--out", required=True, help="new package directory (must not exist)")
    s.add_argument("--key", required=True, help="new Ed25519 key (PEM; encrypted keys ask for the passphrase)")
    s.add_argument("--expect-old-pubkey", help="refuse unless the package is signed by this key")
    s.add_argument("--rekey-from", help="old master key to replace in derived_from (default: the package's own old key)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_resign)

    s = sub.add_parser("rotation-cosign", help="countersign a key-rotation statement with the old key")
    s.add_argument("statement")
    s.add_argument("--key", required=True)
    s.set_defaults(fn=cmd_rotation_cosign)

    s = sub.add_parser("rotation-verify", help="check both signatures of a key-rotation statement")
    s.add_argument("statement")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_rotation_verify)

    s = sub.add_parser("mint", help="fingerprint a checkpoint (safetensors/GPTQ/AWQ/GGUF, or hf:owner/repo@rev read from the hub without a local copy), write a signed package")
    s.add_argument("model")
    s.add_argument("--out", help="package directory (default: MODEL/.aibom)")
    s.add_argument("--name")
    s.add_argument("--license", default="unknown")
    s.add_argument("--key", help="Ed25519 private key (PEM) to sign with")
    s.add_argument("--profile", choices=PROFILES, default="generic")
    s.add_argument("--no-sketch", action="store_true", help="omit quantization-robust sketches (no Tier 2)")
    s.add_argument("--derived-from", help="master package this release (e.g. a GGUF/GPTQ/AWQ quant) was made from")
    s.add_argument("--derived-from-pubkey", help="trusted public key of the master's publisher")
    s.add_argument("--quant-recipe", help="quantization recipe (JSON) used to make this release, signed into the manifest")
    s.add_argument("--model-released", help="model release date or date-time (ISO 8601), recorded in the manifest")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_mint)

    s = sub.add_parser("diff", help="slot-level change map between two checkpoints")
    s.add_argument("a")
    s.add_argument("b")
    s.add_argument("--top", type=int, default=10)
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_diff)

    s = sub.add_parser("verify", help="check a checkpoint (any precision) against a package")
    s.add_argument("model")
    s.add_argument("package")
    s.add_argument("--pubkey", help="trusted publisher public key (hex)")
    s.add_argument("--threshold", type=float, default=0.80, help="sketch cosine for a match")
    s.add_argument("--strict", action="store_true", help="exit 2 unless exact or requantized (for CI)")
    s.add_argument("--permutation", action="store_true",
                   help="match re-ordered neurons, heads (inside their KV group) and experts before judging")
    s.add_argument("--perm-out", help="with --permutation: write the per-group permutation table (JSON) here")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_verify)

    s = sub.add_parser("verify-keyed", help="check a checkpoint against the issuer's keyed sketches (disclosed seeds)")
    s.add_argument("model")
    s.add_argument("package")
    s.add_argument("--keyed-dir", required=True, help="directory with keyed.npy, keyed_uids.npy (from the issuer)")
    s.add_argument("--seeds", help="seeds.json disclosed by the issuer (default: KEYED_DIR/seeds.json)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_verify_keyed)

    s = sub.add_parser("log-append", help="enter a signed package in a transparency log and add its inclusion proof")
    s.add_argument("package")
    s.add_argument("--log", required=True, help="log directory")
    s.add_argument("--log-key", required=True, help="log operator Ed25519 key (PEM)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_log_append)

    s = sub.add_parser("log-verify", help="check a package's inclusion proof against a trusted log key")
    s.add_argument("package")
    s.add_argument("--log-pubkey", required=True)
    s.add_argument("--log", help="log directory: also check consistency and other issuers of the same origin")
    s.add_argument("--rotation", action="append", help="key-rotation statement that explains a change of issuer")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_log_verify)

    s = sub.add_parser("log-lookup", help="list logged issuances of one origin hash")
    s.add_argument("origin")
    s.add_argument("--log", required=True)
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_log_lookup)

    s = sub.add_parser("invariant", help="rotation/permutation-invariant fingerprint; compare two models")
    s.add_argument("a", help="model directory or fingerprint .json")
    s.add_argument("b", nargs="?", help="second model directory or fingerprint .json")
    s.add_argument("--out", help="write the fingerprint of A as JSON")
    s.add_argument("--v2", action="store_true", help="version 2: also invariant to neuron / head rescaling (SCL1)")
    s.add_argument("--threshold", type=float, default=None, help="same-weights threshold (default: calibrated value)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_invariant)

    s = sub.add_parser("rekor-verify", help="verify a package's Rekor entry (rekor.json) or any entry by --log-index")
    s.add_argument("package", nargs="?")
    s.add_argument("--log-index", type=int)
    s.add_argument("--pubkey", help="Rekor public key PEM (default: fetched from the log)")
    s.add_argument("--base", default="https://rekor.sigstore.dev")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_rekor_verify)

    s = sub.add_parser("rekor-submit", help="enter a signed package in a public Rekor log (permanent; needs --yes)")
    s.add_argument("package")
    s.add_argument("--key", required=True, help="issuer Ed25519 key (PEM) that signed the package")
    s.add_argument("--base", default="https://rekor.sigstore.dev", help="log URL (staging: https://rekor.sigstage.dev)")
    s.add_argument("--kind", choices=("dsse", "rekord"), default="dsse", help="dsse logs only hashes (default)")
    s.add_argument("--yes", action="store_true")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_rekor_submit)

    s = sub.add_parser("from-mergekit", help="build lineage from a mergekit YAML")
    s.add_argument("config")
    s.add_argument("--out", required=True)
    s.add_argument("--model", help="merged model directory (enables slot-level ledger)")
    s.add_argument("--source", action="append", help="NAME=DIR of a source model (adds its origin hash)")
    s.add_argument("--license", action="append", help="NAME=LICENSE of a source model")
    s.add_argument("--num-layers", type=int)
    s.add_argument("--name")
    s.add_argument("--key")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_from_mergekit)

    for nm, fn, hlp in (("requant-build", cmd_requant_build, "rebuild a quantized release from its master and recipe (llama.cpp)"),
                        ("requant-check", cmd_requant_check, "check that a quantized release is exactly what its recipe makes from the master")):
        s = sub.add_parser(nm, help=hlp)
        if nm == "requant-check":
            s.add_argument("release", help="the quantized release (.gguf)")
            s.add_argument("--master", required=True, help="master model directory (safetensors)")
        else:
            s.add_argument("master", help="master model directory (safetensors)")
            s.add_argument("--out", required=True, help="where to write the rebuilt .gguf")
        s.add_argument("--recipe", help="recipe JSON (aibom-n/quant-recipe/v1)")
        s.add_argument("--ledger", help="or: the release's ledger package, whose signed manifest holds the recipe")
        s.add_argument("--pubkey", help="trusted publisher key for --ledger")
        s.add_argument("--llama-cpp", required=True, help="llama.cpp checkout at the recipe's commit, with build/bin/llama-quantize")
        s.add_argument("--tmp", default="/tmp", help="directory for the intermediate GGUF (needs about 2 bytes per parameter)")
        s.add_argument("--imatrix", help="importance matrix file, when the recipe names one")
        s.add_argument("--json", action="store_true")
        s.set_defaults(fn=fn)

    s = sub.add_parser("oms-check", help="match an OpenSSF model signature (model-signing) to the ledger, file by file")
    s.add_argument("signature", help="model-signing signature file (sigstore bundle)")
    s.add_argument("package")
    s.add_argument("--model", help="model directory: compare the files on disk and verify the signature")
    s.add_argument("--pubkey", help="trusted Ed25519 key of the ledger publisher")
    s.add_argument("--oms-key", help="public key (PEM) the model signature was made with (elliptic key method)")
    s.add_argument("--oms-cert", help="certificate (PEM) the model signature was made with (certificate method)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_oms_check)

    s = sub.add_parser("export", help="export a package as CycloneDX JSON (1.6 by default, or 1.7) or SPDX 3.0.1")
    s.add_argument("package")
    s.add_argument("-o", "--output")
    s.add_argument("--spec-version", choices=("1.6", "1.7"), default="1.6")
    s.add_argument("--format", choices=("cyclonedx", "spdx3"), default="cyclonedx")
    s.add_argument("--base-url", help="where the package files are published (externalReferences / file locations)")
    s.set_defaults(fn=cmd_export)

    s = sub.add_parser("audit", help="Tier 1-3 audit of a package (and optionally a model)")
    s.add_argument("package")
    s.add_argument("--model")
    s.add_argument("--pubkey")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_audit)

    s = sub.add_parser("components", help="compare non-weight parts (tokenizer, template, configs, code, pickle)")
    s.add_argument("a", help="parent: model dir, GGUF file or package")
    s.add_argument("b", help="child: model dir, GGUF file or package")
    s.add_argument("--only", help="comma-separated kinds or keys to compare (others are listed, not judged)")
    s.add_argument("--strict", action="store_true", help="exit 2 on any warning (for CI)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_components)

    s = sub.add_parser("skills-import", help="add skill cards from a neuron-map export (gmauto aibom-n/ folder)")
    s.add_argument("gm_dir")
    s.add_argument("package")
    s.add_argument("--key", help="Ed25519 key to re-sign the package")
    s.add_argument("--model", help="model directory: check the weights the map was measured on")
    s.add_argument("--only-confirmed", action="store_true", help="skip candidate pools")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_skills_import)

    s = sub.add_parser("skills", help="list the skill cards in a package")
    s.add_argument("package")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_skills_list)

    s = sub.add_parser("plan", help="slot layout of a model (local path, or hf:owner/repo@rev from headers only)")
    s.add_argument("model")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_plan)

    s = sub.add_parser("inspect", help="show package summary or one slot")
    s.add_argument("package")
    s.add_argument("--slot", help="aibom:// URI or slot_uid")
    s.set_defaults(fn=cmd_inspect)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
