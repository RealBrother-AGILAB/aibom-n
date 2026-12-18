"""SEC2: transparency log (RFC 6962 proofs), keyed-sketch verify side, invariant fingerprint."""
import json
import shutil

import numpy as np
import pytest

from aibom_n import translog
from aibom_n.invariant import distance, invariant_fingerprint, singular_values
from aibom_n.manifest import generate_key, load_key, read_manifest, verify_package, write_manifest


def _leaves(n):
    return [translog.leaf_hash({"i": i}) for i in range(n)]


@pytest.mark.parametrize("n", list(range(1, 18)))
def test_inclusion_every_leaf(n):
    hs = _leaves(n)
    rt = translog.root(hs)
    for m in range(n):
        path = translog.audit_path(m, hs)
        assert translog.verify_inclusion(hs[m], m, n, path, rt)
        assert not translog.verify_inclusion(translog.leaf_hash({"i": -1}), m, n, path, rt)
        if path:
            bad = list(path)
            bad[0] = b"\x00" * 32
            assert not translog.verify_inclusion(hs[m], m, n, bad, rt)


@pytest.mark.parametrize("n", [2, 3, 5, 7, 8, 9, 13, 16, 17])
def test_consistency_all_prefixes(n):
    hs = _leaves(n)
    for m in range(1, n):
        p = translog.consistency_proof(m, hs)
        assert translog.verify_consistency(m, n, p, translog.root(hs[:m]), translog.root(hs))
        assert not translog.verify_consistency(m, n, p, translog.root(_leaves(m + 1)[1:]), translog.root(hs))


def _pkg(tmp, name, key):
    pkg = tmp / name
    pkg.mkdir()
    (pkg / "ledger.parquet").write_bytes(b"ledger")
    write_manifest(pkg, {"model": {"name": "m", "origin_hash": "ab" * 32}}, load_key(key))
    return pkg


def test_log_accepts_genuine_and_rejects_resigned(tmp_path):
    ik, ak, lk, fk = (tmp_path / f"{x}.pem" for x in "iafl")
    generate_key(ik), generate_key(ak), generate_key(fk)
    log_pub = generate_key(lk)
    log = tmp_path / "log"
    pkg = _pkg(tmp_path, "pkg", ik)
    translog.append(log, pkg, lk)
    for i in range(4):                                       # other issuances later in the log
        translog.append(log, _pkg(tmp_path, f"o{i}", ik), lk)
    assert verify_package(pkg)["ok"]                         # the proof file is outside the signature
    r = translog.verify(pkg, log_pub, log)
    assert r["ok"] and not r["issuer_conflict"] and r["is_first_issuer"]
    # A4a: re-signed with another key, genuine proof kept
    a4a = tmp_path / "a4a"
    shutil.copytree(pkg, a4a)
    write_manifest(a4a, read_manifest(a4a), load_key(ak))
    assert verify_package(a4a)["ok"]                         # self-consistent signature ...
    r = translog.verify(a4a, log_pub, log)
    assert not r["ok"] and any("manifest_sha256" in e for e in r["errors"])     # ... but not the logged manifest
    # A4b: attacker's own log
    a4b = tmp_path / "a4b"
    shutil.copytree(a4a, a4b)
    translog.append(tmp_path / "fakelog", a4b, fk)
    r = translog.verify(a4b, log_pub)
    assert not r["ok"] and any("trusted log key" in e for e in r["errors"])
    # A4c: attacker enters the re-signed package in the real log: inclusion holds, the conflict shows
    a4c = tmp_path / "a4c"
    shutil.copytree(a4a, a4c)
    translog.append(log, a4c, lk)
    r = translog.verify(a4c, log_pub, log)
    assert r["ok"] and r["issuer_conflict"] and not r["is_first_issuer"]
    # history rewrite is caught by consistency with the old tree head
    lines = (log / translog.ENTRIES).read_text(encoding="utf-8").splitlines()
    lines[0] = lines[0].replace('"m"', '"x"')
    (log / translog.ENTRIES).write_text("\n".join(lines) + "\n", encoding="utf-8")
    r = translog.verify(pkg, log_pub, log)
    assert not r["ok"]


def test_keyed_projection_differs_from_public_and_is_seed_bound():
    from aibom_n.fingerprint import sketch
    m = np.random.default_rng(0).standard_normal((50, 300)).astype(np.float32)
    q, n, k1, k2 = sketch(m, keys=(b"\x01" * 32, b"\x02" * 32))
    q0, n0 = sketch(m)
    assert np.array_equal(q, q0) and np.array_equal(n, n0)          # public sketch unchanged by the keyed option
    assert not np.array_equal(q, k1) and not np.array_equal(k1, k2)
    _, _, k1b = sketch(m, keys=(b"\x01" * 32,))
    assert np.array_equal(k1, k1b)


def test_null_space_attack_passes_public_but_not_keyed():
    """The A1 construction on random rows: public sketch kept, keyed sketch broken."""
    from aibom_n.fingerprint import DEFAULT_SEED, _rademacher, sketch, sketch_cosine
    rng = np.random.default_rng(1)
    dim = 384
    v = rng.standard_normal((40, dim)).astype(np.float32)
    d = rng.standard_normal((40, dim)).astype(np.float32)
    P = _rademacher(DEFAULT_SEED, dim, 0, dim, 32).T.astype(np.float64)
    proj = P.T @ np.linalg.solve(P @ P.T, P)
    vp, dp = v @ proj, d @ proj
    rest = d - dp
    a = np.sqrt((np.sum(v * v, 1) - np.sum(vp * vp, 1)) / np.sum(rest * rest, 1))[:, None]
    w = (vp + a * rest).astype(np.float32)
    key = b"\x07" * 32
    q, _, kq = sketch(v, keys=(key,))
    q2, _, kq2 = sketch(w, keys=(key,))
    assert sketch_cosine(q, q2).min() > 0.99
    assert sketch_cosine(kq, kq2).max() < 0.8


def test_seed_commit_and_read_dir(tmp_path):
    from aibom_n import keyed
    uids = np.arange(5, dtype=np.uint64)
    sk = np.zeros((5, 32), np.int8)
    c = keyed.write_dir(tmp_path / "k", uids, sk, "ab" * 32, 32)
    seeds = {1: b"\x03" * 32}
    c["seed_commits"] = {"1": keyed.seed_commit(seeds[1])}
    keyed.write_seeds(tmp_path / "k" / keyed.SEEDS_FILE, "ab" * 32, seeds)
    assert keyed.read_dir(tmp_path / "k", c)[3] == []
    keyed.write_seeds(tmp_path / "k" / keyed.SEEDS_FILE, "ab" * 32, {1: b"\x04" * 32})
    assert keyed.read_dir(tmp_path / "k", c)[3]


class _Ck:
    def __init__(self, t, cfg=None):
        self.t, self.config = t, cfg or {}

    def names(self):
        return list(self.t)

    def f32(self, n):
        return self.t[n]


def _tiny(rng, L=2, H=16, F=40):
    t = {"model.embed_tokens.weight": rng.standard_normal((50, H)), "model.norm.weight": rng.uniform(.5, 2, H)}
    for i in range(L):
        p = f"model.layers.{i}."
        t[p + "input_layernorm.weight"] = rng.uniform(.5, 2, H)
        t[p + "post_attention_layernorm.weight"] = rng.uniform(.5, 2, H)
        for x, s in (("q", H), ("k", 8), ("v", 8)):
            t[p + f"self_attn.{x}_proj.weight"] = rng.standard_normal((s, H))
        t[p + "self_attn.o_proj.weight"] = rng.standard_normal((H, H))
        t[p + "mlp.gate_proj.weight"] = rng.standard_normal((F, H))
        t[p + "mlp.up_proj.weight"] = rng.standard_normal((F, H))
        t[p + "mlp.down_proj.weight"] = rng.standard_normal((H, F))
    return {k: v.astype(np.float32) for k, v in t.items()}


def test_invariant_fingerprint_rotation_permutation_and_negative():
    rng = np.random.default_rng(3)
    t = _tiny(rng)
    H = 16
    R = np.linalg.qr(rng.standard_normal((H, H)))[0]
    r = {}
    for k, v in t.items():
        if k.endswith("layernorm.weight") or k == "model.norm.weight":
            r[k] = np.ones_like(v)
        elif k == "model.embed_tokens.weight":
            r[k] = v @ R.T
        elif any(x in k for x in ("q_proj", "k_proj", "v_proj")):
            r[k] = (v * t[k.split("self_attn")[0] + "input_layernorm.weight"]) @ R.T
        elif any(x in k for x in ("gate_proj", "up_proj")):
            r[k] = (v * t[k.split("mlp")[0] + "post_attention_layernorm.weight"]) @ R.T
        else:
            r[k] = R @ v
    r["lm_head.weight"] = (t["model.embed_tokens.weight"] * t["model.norm.weight"]) @ R.T
    pi = rng.permutation(40)
    for i in range(2):
        p = f"model.layers.{i}.mlp."
        r[p + "gate_proj.weight"], r[p + "up_proj.weight"] = r[p + "gate_proj.weight"][pi], r[p + "up_proj.weight"][pi]
        r[p + "down_proj.weight"] = r[p + "down_proj.weight"][:, pi]
    fa = invariant_fingerprint(_Ck(t, {"tie_word_embeddings": True}))
    fb = invariant_fingerprint(_Ck({k: v.astype(np.float32) for k, v in r.items()}, {"tie_word_embeddings": False}))
    assert distance(fa, fb) < 1e-5
    fc = invariant_fingerprint(_Ck(_tiny(np.random.default_rng(4)), {"tie_word_embeddings": True}))
    assert distance(fa, fc) > 1e-2


def test_singular_values_match_numpy():
    w = np.random.default_rng(5).standard_normal((70, 30)).astype(np.float32)
    np.testing.assert_allclose(singular_values(w, rows=16), np.linalg.svd(w.astype(np.float64), compute_uv=False),
                               rtol=1e-5)


def test_invariant_v2_survives_rescaling_v1_does_not():
    from aibom_n.invariant import invariant_fingerprint_v2
    rng = np.random.default_rng(9)
    t = _tiny(rng)
    H, F, nh, nkv, hd = 16, 40, 4, 2, 4
    cfg = {"tie_word_embeddings": True, "num_attention_heads": nh, "num_key_value_heads": nkv, "head_dim": hd}
    for k in list(t):
        if k.endswith("q_proj.weight"):
            t[k] = rng.standard_normal((nh * hd, H)).astype(np.float32)
        if k.endswith("k_proj.weight") or k.endswith("v_proj.weight"):
            t[k] = rng.standard_normal((nkv * hd, H)).astype(np.float32)
        if k.endswith("o_proj.weight"):
            t[k] = rng.standard_normal((H, nh * hd)).astype(np.float32)
    s = {k: v.astype(np.float64).copy() for k, v in t.items()}
    for i in range(2):
        p = f"model.layers.{i}."
        c = np.exp(rng.uniform(-1.4, 1.4, F)) * rng.choice([-1, 1], F)
        s[p + "mlp.up_proj.weight"] *= c[:, None]
        s[p + "mlp.down_proj.weight"] /= c[None, :]
        for g in range(nkv):
            a = 2.5
            B = np.linalg.qr(rng.standard_normal((hd, hd)))[0] * np.exp(rng.uniform(-.7, .7, hd))[None, :]
            ks = slice(g * hd, (g + 1) * hd)
            s[p + "self_attn.k_proj.weight"][ks] /= a
            s[p + "self_attn.v_proj.weight"][ks] = B @ s[p + "self_attn.v_proj.weight"][ks]
            for h in range(g * nh // nkv, (g + 1) * nh // nkv):
                qs = slice(h * hd, (h + 1) * hd)
                s[p + "self_attn.q_proj.weight"][qs] *= a
                s[p + "self_attn.o_proj.weight"][:, qs] = s[p + "self_attn.o_proj.weight"][:, qs] @ np.linalg.inv(B)
    s = {k: v.astype(np.float32) for k, v in s.items()}
    a2 = invariant_fingerprint_v2(_Ck(t, cfg))
    b2 = invariant_fingerprint_v2(_Ck(s, cfg))
    assert distance(a2, b2) < 1e-4
    assert distance(invariant_fingerprint(_Ck(t, cfg)), invariant_fingerprint(_Ck(s, cfg))) > 1e-2
