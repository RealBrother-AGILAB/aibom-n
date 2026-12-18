"""SEC2 function-preserving attack copies of a Llama-family checkpoint (A2 rotation, A3 FFN neuron permutation).
Written as BF16 safetensors shards next to a copied config (tie_word_embeddings false after A2).

usage: python bench/sec2_attacks.py MASTER_DIR OUT_DIR {rot,perm,rotperm,scale,rotpermscale} SEED [f32]
"scale" (SCL1 A5): SwiGLU neuron up/down rescaling, per-KV-group q/k rescaling, per-KV-group v/o change of basis
"""
import json, shutil, sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from aibom_n.formats import open_model

src, out, kind, seed = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
DT = torch.float32 if (len(sys.argv) > 5 and sys.argv[5] == "f32") else torch.bfloat16
out.mkdir(parents=True, exist_ok=True)
ck = open_model(src)
cfg = json.loads((src / "config.json").read_text())
L = cfg["num_hidden_layers"]
H = cfg["hidden_size"]
names = set(ck.names())
rng = np.random.default_rng(seed)
rot = "rot" in kind
perm = "perm" in kind
scale = "scale" in kind
nh = cfg["num_attention_heads"]
nkv = cfg.get("num_key_value_heads") or nh
hd = cfg.get("head_dim") or H // nh
if rot:
    q, r = np.linalg.qr(rng.standard_normal((H, H)))
    R = (q * np.sign(np.diag(r))[None, :]).astype(np.float64)       # Haar-distributed orthogonal


class Shards:
    def __init__(self, d, limit=1 << 30):
        self.d, self.limit, self.buf, self.size, self.files, self.map = d, limit, {}, 0, [], {}

    def add(self, n, a):
        t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(DT)
        self.buf[n] = t
        self.size += t.numel() * t.element_size()
        if self.size >= self.limit:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        f = f"model-{len(self.files) + 1:05d}.safetensors"
        save_file(self.buf, str(self.d / f), metadata={"format": "pt"})
        self.files.append(f)
        self.map.update({n: f for n in self.buf})
        self.buf, self.size = {}, 0

    def close(self):
        self.flush()
        total = sum((self.d / f).stat().st_size for f in self.files)
        (self.d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total},
                                                                        "weight_map": self.map}, indent=1))


def rd(w, g=None):           # reading matrix: fold norm, then W R^T
    w = w.astype(np.float64)
    if g is not None:
        w = w * g[None, :]
    return w @ R.T if rot else w


def wr(w):                    # writing matrix: R W
    return R @ w.astype(np.float64) if rot else w


sh = Shards(out)
emb = ck.f32("model.embed_tokens.weight")
head = ck.f32("lm_head.weight") if "lm_head.weight" in names else emb
gf = ck.f32("model.norm.weight")
for i in range(L):
    p = f"model.layers.{i}."
    g1, g2 = ck.f32(p + "input_layernorm.weight"), ck.f32(p + "post_attention_layernorm.weight")
    att = {t: rd(ck.f32(p + f"self_attn.{t}_proj.weight"), g1 if rot else None) for t in ("q", "k", "v")}
    bias = {t: ck.f32(p + f"self_attn.{t}_proj.bias").astype(np.float64) for t in ("q", "k", "v")
            if p + f"self_attn.{t}_proj.bias" in names}
    o_w = wr(ck.f32(p + "self_attn.o_proj.weight"))
    if scale:
        per = nh // nkv
        o_w = o_w.astype(np.float64)
        for g in range(nkv):
            c = np.exp(rng.uniform(-np.log(4), np.log(4))) * rng.choice([-1, 1])
            ks = slice(g * hd, (g + 1) * hd)
            att["k"][ks] = att["k"][ks] / c
            if "k" in bias:
                bias["k"][ks] = bias["k"][ks] / c
            Qb, _ = np.linalg.qr(rng.standard_normal((hd, hd)))
            B = Qb * np.exp(rng.uniform(-np.log(2), np.log(2), hd))[None, :]
            Binv = np.linalg.inv(B)
            att["v"][ks] = B @ att["v"][ks]
            if "v" in bias:
                bias["v"][ks] = B @ bias["v"][ks]
            for h in range(g * per, (g + 1) * per):
                qs = slice(h * hd, (h + 1) * hd)
                att["q"][qs] = att["q"][qs] * c
                if "q" in bias:
                    bias["q"][qs] = bias["q"][qs] * c
                o_w[:, qs] = o_w[:, qs] @ Binv
    for t in ("q", "k", "v"):
        sh.add(p + f"self_attn.{t}_proj.weight", att[t])
        if t in bias:
            sh.add(p + f"self_attn.{t}_proj.bias", bias[t])
    for extra in ("self_attn.q_norm.weight", "self_attn.k_norm.weight"):
        if p + extra in names:
            sh.add(p + extra, ck.f32(p + extra))
    sh.add(p + "self_attn.o_proj.weight", o_w)
    gate = rd(ck.f32(p + "mlp.gate_proj.weight"), g2 if rot else None)
    up = rd(ck.f32(p + "mlp.up_proj.weight"), g2 if rot else None)
    down = wr(ck.f32(p + "mlp.down_proj.weight"))
    if perm:
        pi = rng.permutation(gate.shape[0])
        gate, up, down = gate[pi], up[pi], down[:, pi]
    if scale:
        sc = np.exp(rng.uniform(-np.log(4), np.log(4), up.shape[0])) * rng.choice([-1, 1], up.shape[0])
        up = up.astype(np.float64) * sc[:, None]
        down = down.astype(np.float64) / sc[None, :]
    sh.add(p + "mlp.gate_proj.weight", gate)
    sh.add(p + "mlp.up_proj.weight", up)
    sh.add(p + "mlp.down_proj.weight", down)
    sh.add(p + "input_layernorm.weight", np.ones_like(g1) if rot else g1)
    sh.add(p + "post_attention_layernorm.weight", np.ones_like(g2) if rot else g2)
def rows_rot(w, g=None, step=16384):      # big vocab matrices: rotate in row chunks, float32 out
    out_ = np.empty(w.shape, np.float32)
    for a in range(0, w.shape[0], step):
        c = w[a:a + step].astype(np.float64)
        if g is not None:
            c = c * g[None, :]
        out_[a:a + step] = c @ R.T
    return out_


if rot:
    sh.flush()
    sh.add("model.embed_tokens.weight", rows_rot(emb))
    sh.flush()
    sh.add("lm_head.weight", rows_rot(head, gf))
    sh.add("model.norm.weight", np.ones_like(gf))
    cfg["tie_word_embeddings"] = False
else:
    sh.add("model.embed_tokens.weight", emb)
    if "lm_head.weight" in names:
        sh.add("lm_head.weight", head)
    sh.add("model.norm.weight", gf)
sh.close()
cfg["torch_dtype"] = "float32" if DT == torch.float32 else "bfloat16"
(out / "config.json").write_text(json.dumps(cfg, indent=1))
for f in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "vocab.json", "merges.txt",
          "special_tokens_map.json"):
    if (src / f).exists():
        shutil.copy(src / f, out / f)
(out / "attack.json").write_text(json.dumps({"attack": kind, "seed": seed, "source": str(src.name)}))
print("written", out, len(sh.files), "shards")
