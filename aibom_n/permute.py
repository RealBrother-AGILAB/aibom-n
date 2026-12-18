"""Permutation alignment (dev19, PERM1).

Some re-orderings of a transformer change no function and no slot content, only slot addresses:

* FFN neurons inside one MLP (rows of gate/up, columns of down, same order);
* query heads inside their GQA group, and whole KV head groups together with their query heads;
* MoE experts as whole blocks (router row together with the expert's neurons).

A copy shuffled this way fails an address-by-address comparison (its neurons look foreign). align() finds,
for every candidate slot of those kinds, the recorded slot it is:

1. exact fingerprint (a pure re-ordering ends here);
2. sketch: among the slots left, an edge joins a candidate slot and a recorded slot when they pass verify's
   own match rule (sketch cosine >= match and |log norm ratio| <= norm_tol, plain or canonical); mutual best
   edges are taken first, the rest by maximum-weight assignment (Hungarian) over the edges only.

Heads may only land in the GQA group their KV head was matched to; experts are matched first by router row,
then by the overlap of their neurons' exact fingerprints. The candidate uids come back relabelled to the
recorded addresses, so verify can judge the relabelled copy with its usual rules.

Each sketch-stage group gets a p-value: how likely that many accepted edges are between unrelated slots,
using P_EDGE_NULL, the edge rate measured between independently trained models (pythia-14m seeds 0-3, all
six cross pairs, same layer and slot kind; calibrated before the PERM1 gates, see NULL_SOURCE).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .slots import DENSE_BLOCK, UnitType

# Edge rate between unrelated slots under verify's match rule (cos >= 0.80, |log norm ratio| <= 0.15, plain or
# canonical sketch). Measured once, before the PERM1 gates (perm1/calibrate_null.py), and fixed here.
P_EDGE_NULL = 1.9072320225104238e-06
NULL_SOURCE = ("pythia-14m seeds 0-3, all 6 cross pairs, same layer and slot kind: 17 edges in 9,437,760 slot pairs "
               "(ffn 17/9,437,184, head 0/576); (edges+1)/(pairs+1). Calibrated 2026-12-17 before the PERM1 gates")

PERMUTABLE = (UnitType.FFN_NEURON, UnitType.ATTN_HEAD, UnitType.PROJ_ROW)
DENSE_LSA_MAX = 4096          # larger leftover edge sets are matched greedily by weight


def _split(uids: np.ndarray):
    u = uids.astype(np.uint64)
    return ((u >> np.uint64(60)).astype(np.int64), ((u >> np.uint64(48)) & np.uint64(0xFFF)).astype(np.int64),
            ((u >> np.uint64(32)) & np.uint64(0xFFFF)).astype(np.int64), (u & np.uint64(0xFFFFFFFF)).astype(np.int64))


def _groups(uids: np.ndarray) -> dict[tuple[int, int, int], np.ndarray]:
    """(unit_type, layer, block) -> positions sorted by unit index."""
    ut, ly, bl, ix = _split(uids)
    out: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for p in np.lexsort((ix, bl, ly, ut)):
        out[(int(ut[p]), int(ly[p]), int(bl[p]))].append(int(p))
    return {k: np.array(v, dtype=np.int64) for k, v in out.items()}


def _unit(sk: np.ndarray) -> np.ndarray:
    a = sk.astype(np.float32)
    n = np.linalg.norm(a, axis=1, keepdims=True)
    return np.divide(a, n, out=np.zeros_like(a), where=n > 0)


class _Side:
    """Sketch data of one side (recorded ledger or candidate), indexed by position."""

    def __init__(self, fps, sk, nm, skc=None, nmc=None):
        self.fps, self.sk, self.nm, self.skc, self.nmc = fps, sk, nm, skc, nmc


def _edges(L: _Side, C: _Side, lpos, cpos, match, norm_tol, allowed=None, chunk=1024):
    """Acceptable edges (ci, li, weight) between candidate positions cpos and recorded positions lpos
    (indices into cpos / lpos)."""
    if L.sk is None or C.sk is None or not len(lpos) or not len(cpos):
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float32)
    variants = [(L.sk, L.nm, C.sk, C.nm)]
    if L.skc is not None and C.skc is not None:
        variants.append((L.skc, L.nmc, C.skc, C.nmc))
    ci_all, li_all, w_all = [], [], []
    for a0 in range(0, len(cpos), chunk):
        cp = cpos[a0:a0 + chunk]
        best = None
        for lsk, lnm, csk, cnm in variants:
            cos = _unit(csk[cp]) @ _unit(lsk[lpos]).T
            ln = lnm[lpos].astype(np.float64)[None, :]
            cn = cnm[cp].astype(np.float64)[:, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                lr = np.abs(np.log(np.where((ln > 0) & (cn > 0), cn / ln, np.where(ln == cn, 1.0, np.inf))))
            ok = (cos >= match) & (lr <= norm_tol)
            w = np.where(ok, cos, -np.inf)
            best = w if best is None else np.maximum(best, w)
        if allowed is not None:
            best = np.where(allowed[a0:a0 + chunk], best, -np.inf)
        r, c = np.nonzero(np.isfinite(best))
        ci_all.append(r + a0)
        li_all.append(c)
        w_all.append(best[r, c].astype(np.float32))
    return np.concatenate(ci_all), np.concatenate(li_all), np.concatenate(w_all)


def _assign(ci, li, w, nc, nl) -> list[tuple[int, int]]:
    """Maximum-weight matching over the given edges: mutual best first, then Hungarian (or greedy)."""
    if not len(ci):
        return []
    pairs: list[tuple[int, int]] = []
    best_c = np.full(nc, -1, np.int64)
    best_cw = np.full(nc, -np.inf)
    best_l = np.full(nl, -1, np.int64)
    best_lw = np.full(nl, -np.inf)
    for a, b, x in zip(ci, li, w):
        if x > best_cw[a]:
            best_cw[a], best_c[a] = x, b
        if x > best_lw[b]:
            best_lw[b], best_l[b] = x, a
    used_c = np.zeros(nc, bool)
    used_l = np.zeros(nl, bool)
    for a in range(nc):
        b = best_c[a]
        if b >= 0 and best_l[b] == a:
            pairs.append((a, int(b)))
            used_c[a] = used_l[b] = True
    keep = ~used_c[ci] & ~used_l[li]
    ci, li, w = ci[keep], li[keep], w[keep]
    if not len(ci):
        return pairs
    rows, cols = np.unique(ci), np.unique(li)
    if max(len(rows), len(cols)) <= DENSE_LSA_MAX:
        from scipy.optimize import linear_sum_assignment
        ri = {int(r): k for k, r in enumerate(rows)}
        cj = {int(c): k for k, c in enumerate(cols)}
        cost = np.full((len(rows), len(cols)), 4.0)
        for a, b, x in zip(ci, li, w):
            cost[ri[int(a)], cj[int(b)]] = -float(x)
        rr, cc = linear_sum_assignment(cost)
        for r_, c_ in zip(rr, cc):
            if cost[r_, c_] < 4.0:
                pairs.append((int(rows[r_]), int(cols[c_])))
    else:
        for k in np.argsort(-w, kind="stable"):
            a, b = int(ci[k]), int(li[k])
            if not used_c[a] and not used_l[b]:
                pairs.append((a, b))
                used_c[a] = used_l[b] = True
    return pairs


def _poisson_sf(k: int, lam: float) -> float:
    """P(X >= k), X ~ Poisson(lam)."""
    if k <= 0:
        return 1.0
    from scipy.stats import poisson
    return float(poisson.sf(k - 1, lam))


def _match_group(L: _Side, C: _Side, lpos, cpos, match, norm_tol, allowed=None):
    """Pairs (cand position, recorded position, stage) inside one group, and the sketch-stage statistics."""
    pairs = []
    byfp: dict[bytes, list[int]] = defaultdict(list)
    if L.fps is not None:
        for j, p in enumerate(lpos):
            byfp[L.fps[p]].append(j)
    used_l = np.zeros(len(lpos), bool)
    rest_c = []
    for i, p in enumerate(cpos):
        hit = None
        for j in byfp.get(C.fps[p], ()):
            if not used_l[j] and (allowed is None or allowed[i, j]):
                hit = j
                break
        if hit is None:
            rest_c.append(i)
        else:
            used_l[hit] = True
            pairs.append((i, hit, "exact"))
    rest_l = np.flatnonzero(~used_l)
    rest_c = np.array(rest_c, dtype=np.int64)
    stat = {"n_left": int(len(rest_c)), "sketch_pairs": 0, "p_value": None}
    if len(rest_c) and len(rest_l):
        sub_allowed = allowed[np.ix_(rest_c, rest_l)] if allowed is not None else None
        ci, li, w = _edges(L, C, lpos[rest_l], cpos[rest_c], match, norm_tol, sub_allowed)
        for a, b in _assign(ci, li, w, len(rest_c), len(rest_l)):
            pairs.append((int(rest_c[a]), int(rest_l[b]), "sketch"))
        k = sum(1 for x in pairs if x[2] == "sketch")
        lam = float(len(rest_c)) * float(len(rest_l)) * float(P_EDGE_NULL or 0.0)
        stat.update({"sketch_pairs": k, "edges": int(len(ci)), "lambda_null": lam,
                     "p_value": _poisson_sf(k, lam) if k else 1.0})
    return pairs, stat


def _complete(pairs, nc, nl):
    """Give unmatched candidate slots the unmatched recorded addresses: same index first, then in order."""
    mc = {a: b for a, b, _ in pairs}
    taken = set(mc.values())
    free_l = [j for j in range(nl) if j not in taken]
    free_set = set(free_l)
    out = dict(mc)
    left = []
    for i in range(nc):
        if i in out:
            continue
        if i in free_set:
            out[i] = i
            free_set.discard(i)
        else:
            left.append(i)
    rest = [j for j in free_l if j in free_set]
    for i, j in zip(left, rest):
        out[i] = j
    return out


def align(led, uid: np.ndarray, fps, sk, nm, canon: dict | None, match: float, norm_tol: float,
          table: bool = False):
    """Relabel candidate uids to the recorded addresses they match. Returns (new_uid, report)."""
    L = _Side(led.weight_fp_b3, led.sketch, led.norm_f16,
              led.sketch_c if canon else None, led.norm_c if canon else None)
    C = _Side(fps, sk, nm, canon.get("sk") if canon else None, canon.get("nm") if canon else None)
    lg, cg = _groups(led.slot_uid), _groups(uid)
    new_uid = uid.astype(np.uint64).copy()
    rep: dict = {"by_kind": {}, "experts": {}, "groups_moved": 0, "slots_moved": 0, "p_values": [],
                 "constraint": "heads inside their KV group; experts as blocks"}
    tab: dict = {}
    kinds: dict[str, dict] = defaultdict(lambda: {"slots": 0, "exact": 0, "sketch": 0, "unmatched": 0, "moved": 0})

    def relabel(key_c, key_l, pairs, nc, nl, lpos, cpos):
        full = _complete(pairs, nc, nl)
        moved = 0
        for i in range(nc):
            if i in full:
                new_uid[cpos[i]] = led.slot_uid[lpos[full[i]]]
                moved += int(i != full[i] or key_c[2] != key_l[2])
            else:                                   # more candidate slots than recorded: park outside the numbering
                new_uid[cpos[i]] = (int(uid[cpos[i]]) & ~0xFFFFFFFF) | (0xFFFF0000 + i)
        return full, moved

    # 1. experts: router rows (exact, then sketch), checked against neuron fingerprint overlap
    layers_moe = sorted({k[1] for k in cg if k[0] == UnitType.ROUTER_ROW})
    expert_map: dict[int, dict[int, int]] = {}
    for ly in layers_moe:
        c_blocks = sorted(k[2] for k in cg if k[0] == UnitType.ROUTER_ROW and k[1] == ly)
        l_blocks = sorted(k[2] for k in lg if k[0] == UnitType.ROUTER_ROW and k[1] == ly)
        if not l_blocks:
            continue
        cpos = np.array([cg[(UnitType.ROUTER_ROW, ly, b)][0] for b in c_blocks])
        lpos = np.array([lg[(UnitType.ROUTER_ROW, ly, b)][0] for b in l_blocks])
        pairs, stat = _match_group(L, C, lpos, cpos, match, norm_tol)
        sigma = {c_blocks[a]: l_blocks[b] for a, b, _ in pairs}
        # neuron-fingerprint overlap for every candidate expert vs its mapped recorded expert
        lfp = {b: set(L.fps[p] for p in lg.get((UnitType.FFN_NEURON, ly, b), [])) for b in l_blocks} if L.fps else {}
        overlap = {}
        for b in c_blocks:
            cp = cg.get((UnitType.FFN_NEURON, ly, b), [])
            if b in sigma and lfp and len(cp):
                overlap[b] = sum(1 for p in cp if C.fps[p] in lfp.get(sigma[b], ())) / len(cp)
        # experts the router could not place: by best neuron overlap among the recorded experts left
        free = [e for e in l_blocks if e not in set(sigma.values())]
        for b in c_blocks:
            if b in sigma or not lfp:
                continue
            cp = cg.get((UnitType.FFN_NEURON, ly, b), [])
            sc = [(sum(1 for p in cp if C.fps[p] in lfp[e]) / max(len(cp), 1), e) for e in free]
            if sc and max(sc)[0] >= 0.5:
                e = max(sc)[1]
                sigma[b] = e
                free.remove(e)
                overlap[b] = max(sc)[0]
        full, moved = relabel((UnitType.ROUTER_ROW, ly, -1), (UnitType.ROUTER_ROW, ly, -1),
                              [(c_blocks.index(b), l_blocks.index(e), "") for b, e in sigma.items()],
                              len(c_blocks), len(l_blocks), lpos, cpos)
        # every candidate expert gets a recorded block (unplaced ones the free blocks), so labels never collide
        expert_map[ly] = {c_blocks[i]: (l_blocks[full[i]] if i in full else 0xEFFF - i) for i in range(len(c_blocks))}
        k = kinds["router"]
        k["slots"] += len(c_blocks)
        k["exact"] += sum(1 for x in pairs if x[2] == "exact")
        k["sketch"] += sum(1 for x in pairs if x[2] == "sketch")
        k["unmatched"] += len(c_blocks) - len(sigma)
        k["moved"] += sum(1 for b, e in sigma.items() if b != e)
        rep["experts"][str(ly)] = {"moved": sum(1 for b, e in sigma.items() if b != e), "placed": len(sigma),
                                   "experts": len(c_blocks),
                                   "neuron_overlap_min": round(min(overlap.values()), 4) if overlap else None}
        if table:
            tab[f"experts/L{ly}"] = [sigma.get(b) for b in c_blocks]

    # 2. KV heads, then query heads (restricted to their KV group), then FFN neurons (inside mapped experts)
    order = sorted((k for k in cg if k[0] in PERMUTABLE), key=lambda k: (k[1], [UnitType.PROJ_ROW,
                   UnitType.ATTN_HEAD, UnitType.FFN_NEURON].index(k[0]), k[2]))
    kv_map: dict[int, dict[int, int]] = {}
    for key in order:
        ut, ly, b = key
        lb = expert_map.get(ly, {}).get(b, b) if b != DENSE_BLOCK else b
        lkey = (ut, ly, lb)
        if lkey not in lg:
            if lb != b:                              # unplaced expert: keep its slots apart from the recorded ones
                for i, p in enumerate(cg[key]):
                    new_uid[p] = (int(ut) << 60) | (ly << 48) | (lb << 32) | i
            continue
        cpos, lpos = cg[key], lg[lkey]
        nc, nl = len(cpos), len(lpos)
        allowed = None
        if ut == UnitType.ATTN_HEAD and ly in kv_map:
            nkv_c = len(cg.get((UnitType.PROJ_ROW, ly, b), [])) or 1
            nkv_l = len(lg.get((UnitType.PROJ_ROW, ly, lb), [])) or 1
            gc, gl = max(nc // nkv_c, 1), max(nl // nkv_l, 1)
            m = kv_map[ly]
            allowed = np.zeros((nc, nl), bool)
            for i in range(nc):
                g = m.get(i // gc)
                if g is None:
                    allowed[i, :] = True            # KV head not placed: no constraint to apply
                else:
                    allowed[i, g * gl:(g + 1) * gl] = True
        pairs, stat = _match_group(L, C, lpos, cpos, match, norm_tol, allowed)
        full, moved = relabel(key, lkey, pairs, nc, nl, lpos, cpos)
        if ut == UnitType.PROJ_ROW:
            kv_map[ly] = {a: bb for a, bb, _ in pairs}
        name = UnitType(ut).short
        k = kinds[name]
        k["slots"] += nc
        k["exact"] += sum(1 for x in pairs if x[2] == "exact")
        k["sketch"] += sum(1 for x in pairs if x[2] == "sketch")
        k["unmatched"] += nc - len(pairs)
        k["moved"] += moved
        if moved:
            rep["groups_moved"] += 1
        if stat["p_value"] is not None:
            rep["p_values"].append({"group": f"{name}/L{ly}/B{'-' if b == DENSE_BLOCK else b}", **stat})
        if table and (moved or b != lb):
            tab[f"{name}/L{ly}/B{'-' if b == DENSE_BLOCK else b}"] = [int(full[i]) for i in range(nc)]
    rep["by_kind"] = dict(kinds)
    rep["slots_moved"] = int(sum(v["moved"] for v in kinds.values()))
    pv = [x["p_value"] for x in rep["p_values"] if x["sketch_pairs"]]
    rep["p_value_max"] = max(pv) if pv else None
    rep["p_value_min"] = min(pv) if pv else None
    rep["p_edge_null"] = P_EDGE_NULL
    rep["null_source"] = NULL_SOURCE
    if table:
        rep["table"] = tab
    return new_uid, rep
