"""Measure sketch robustness on real checkpoints (decides K and thresholds)."""
import sys, json, time
import numpy as np
from aibom_n.tensors import Checkpoint
from aibom_n.arch import plan
from aibom_n.quantsim import quantize, SCHEMES
from aibom_n.fingerprint import sketch, sketch_cosine, norm_ratio
from aibom_n.slots import UnitType

base = Checkpoint(sys.argv[1]); others = {k: Checkpoint(v) for k, v in (a.split("=") for a in sys.argv[2:])}
p = plan(base)
def sk(ck, k):
    S, N, T = [], [], []
    for g in p.groups:
        s, n = sketch(g.matrix(ck), k=k); S.append(s); N.append(n); T += [g.unit_type]*g.count
    return np.concatenate(S), np.concatenate(N), np.array(T)
res = {}
for k in (32, 64):
    S0, N0, T = sk(base, k)
    mask = T != UnitType.TENSOR
    out = {}
    for sch in SCHEMES:
        t = time.time(); q = quantize(base, sch); S1, N1, _ = sk(q, k)
        c = sketch_cosine(S0, S1)[mask]; r = norm_ratio(N0, N1)[mask]
        out[sch] = dict(cos_min=float(c.min()), cos_p01=float(np.percentile(c, 0.1)), cos_med=float(np.median(c)),
                        logr_max=float(np.abs(np.log(r)).max()))
    # impostor: same model, neighbouring slot
    c = sketch_cosine(S0[mask], np.roll(S0[mask], 1, axis=0))
    out["impostor_shift"] = dict(cos_max=float(c.max()), cos_p999=float(np.percentile(c, 99.9)), cos_med=float(np.median(c)))
    for name, ck in others.items():
        S2, N2, _ = sk(ck, k); c = sketch_cosine(S0, S2)[mask]
        out[name] = dict(cos_min=float(c.min()), cos_p01=float(np.percentile(c, 0.1)), cos_p50=float(np.median(c)), cos_p999=float(np.percentile(c, 99.9)), cos_max=float(c.max()))
    res[k] = out
print(json.dumps(res, indent=1))
