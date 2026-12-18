"""Readers for deployed (quantized) model formats.

Every reader exposes the same interface as tensors.Checkpoint, with Hugging Face
tensor names and [out, in] weight shapes, so a served model in any of these
formats can be checked against a package minted from the master checkpoint:

* safetensors (BF16/F16/F32/FP8)          -> tensors.Checkpoint
* GPTQ (AutoGPTQ / AutoRound export, 2-8 bit, g_idx, v1 or v2 zero points)
* AWQ  (AutoAWQ GEMM, 4 bit)
* GGUF (llama.cpp; all types gguf.quants can dequantize, incl. K- and I-quants;
        llama-arch Q/K RoPE permutation undone; stacked MoE experts split)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .tensors import Checkpoint


def open_model(path, gguf_unpermute: str = "auto"):
    p = Path(path)
    if p.is_file() and p.suffix == ".gguf":
        return GGUFCheckpoint(p, gguf_unpermute)
    if p.is_dir() and list(p.glob("*.gguf")) and not list(p.glob("*.safetensors")):
        files = sorted(p.glob("*.gguf"))
        if len(files) != 1:
            raise ValueError(f"{p}: several .gguf files, pass one explicitly")
        return GGUFCheckpoint(files[0], gguf_unpermute)
    from .readers.merged import MergedView, is_merged
    ck = _open_safetensors(p)
    if is_merged(ck.names()):              # dev21: GraniteMoE / Phi-3 merged projections -> separate tensors
        return MergedView(ck)
    return ck


def _open_safetensors(p: Path):
    return apply_views(Checkpoint(p))


def apply_views(ck):
    """Quantized-format readers and fused-expert views over a safetensors checkpoint (local, or header-only
    remote.HFHeaders: the views need names, shapes and config only until values are read)."""
    from .readers import _qc as _rq, detect
    cls = detect(ck)                       # FP8 (native / compressed-tensors), NVFP4 (ModelOpt / CT), MXFP4
    view = cls(ck, _rq(ck)) if cls is not None else None
    from .readers.gptoss import GptOssExperts, is_fused
    if is_fused((view or ck).names()):     # gpt-oss fused experts -> per-expert tensors (BF16 or MXFP4)
        return GptOssExperts(view or ck)
    if view is not None:
        return view
    qc = _quant_config(ck)
    if qc or any(n.endswith(".qweight") for n in ck.names()):
        return PackedCheckpoint(ck, qc or {})
    return ck


def _quant_config(ck: Checkpoint) -> dict:
    qc = dict(ck.config.get("quantization_config") or {})
    for f in ("quantize_config.json", "quantization_config.json"):
        extra = (getattr(ck, "extra_json", None) or {}).get(f)
        fp = ck.root / f if ck.root is not None else None
        if extra is not None:
            qc = {**extra, **qc}
        elif fp is not None and fp.exists():
            qc = {**json.loads(fp.read_text(encoding="utf-8")), **qc}
    return qc


# ---------------------------------------------------------------------- GPTQ / AWQ

_AWQ_REVERSE = [0, 4, 1, 5, 2, 6, 3, 7]


def _unpack_rows(q: np.ndarray, bits: int) -> np.ndarray:
    """int32 [r, c] packing along rows -> [r * 32/bits, c]."""
    per, mask = 32 // bits, (1 << bits) - 1
    u = q.astype(np.uint32)
    out = np.stack([(u >> np.uint32(bits * i)) & np.uint32(mask) for i in range(per)], axis=1)
    return out.reshape(q.shape[0] * per, q.shape[1]).astype(np.int32)


def _unpack_cols(q: np.ndarray, bits: int, order=None) -> np.ndarray:
    """int32 [r, c] packing along columns -> [r, c * 32/bits]."""
    per, mask = 32 // bits, (1 << bits) - 1
    u = q.astype(np.uint32)
    out = np.stack([(u >> np.uint32(bits * i)) & np.uint32(mask) for i in range(per)], axis=2)
    if order is not None:
        out = out[:, :, order]          # nibble order[k] holds column k
    return out.reshape(q.shape[0], q.shape[1] * per).astype(np.int32)


class PackedCheckpoint:
    """GPTQ or AWQ checkpoint seen as dequantized float32 [out, in] weights."""

    def __init__(self, ck: Checkpoint, qc: dict):
        self.ck, self.qc = ck, qc
        self.config = dict(ck.config)
        self.root = ck.root
        method = (qc.get("quant_method") or "").lower()
        self.method = method or ("awq" if qc.get("version", "").lower() in ("gemm", "gemv") else "gptq")
        self.bits = int(qc.get("bits") or qc.get("w_bit") or 4)
        self.group = int(qc.get("group_size") or qc.get("q_group_size") or 128)
        fmt = str(qc.get("checkpoint_format", "gptq")).lower()
        self.zero_offset = 0 if (self.method == "awq" or fmt == "gptq_v2") else 1   # AutoGPTQ v1 stores zero - 1
        self._q = {n[: -len(".qweight")] for n in ck.names() if n.endswith(".qweight")}
        self._names = sorted({f"{p}.weight" for p in self._q} |
                             {n for n in ck.names() if not any(n.startswith(p + ".") and
                              n.rsplit(".", 1)[1] in ("qweight", "qzeros", "scales", "g_idx") for p in self._q)})

    def names(self):
        return self._names

    def origin_hash(self) -> str:
        return self.ck.origin_hash()

    def weight_bytes(self) -> int:
        return sum(f.stat().st_size for f in self.root.glob("*.safetensors"))

    def __contains__(self, n):
        return n in set(self._names)

    def _prefix(self, n):
        p = n[: -len(".weight")] if n.endswith(".weight") else None
        return p if p in self._q else None

    def shape(self, n):
        p = self._prefix(n)
        if p is None:
            return self.ck.shape(n)
        per = 32 // self.bits
        qw = self.ck.shape(f"{p}.qweight")
        if self.method == "awq":
            return (qw[1] * per, qw[0])
        return (self.ck.shape(f"{p}.scales")[1], qw[0] * per)

    def dtype(self, n):
        return f"{self.method.upper()}_INT{self.bits}" if self._prefix(n) else self.ck.dtype(n)

    def raw(self, n):
        return self.f32(n)

    def f32(self, n):
        p = self._prefix(n)
        if p is None:
            return self.ck.f32(n)
        qw = np.array(self.ck.raw(f"{p}.qweight"))
        qz = np.array(self.ck.raw(f"{p}.qzeros"))
        sc = self.ck.f32(f"{p}.scales")
        if self.method == "awq":
            w = _unpack_cols(qw, self.bits, _AWQ_REVERSE)            # [in, out]
            z = _unpack_cols(qz, self.bits, _AWQ_REVERSE)            # [groups, out]
            g = np.arange(w.shape[0]) // self.group
        else:
            w = _unpack_rows(qw, self.bits)                          # [in, out]
            z = _unpack_cols(qz, self.bits) + self.zero_offset       # [groups, out]
            gi = f"{p}.g_idx"
            g = np.array(self.ck.raw(gi)).astype(np.int64) if gi in self.ck else np.arange(w.shape[0]) // self.group
        deq = (w - z[g]).astype(np.float32) * sc[g]
        return np.ascontiguousarray(deq.T)


# ---------------------------------------------------------------------- GGUF

_GGUF_MAP = [
    (r"^token_embd\.weight$", "model.embed_tokens.weight"),
    (r"^output_norm\.weight$", "model.norm.weight"),
    (r"^output\.weight$", "lm_head.weight"),
    (r"^blk\.(\d+)\.attn_norm\.weight$", "model.layers.{0}.input_layernorm.weight"),
    (r"^blk\.(\d+)\.ffn_norm\.weight$", "model.layers.{0}.post_attention_layernorm.weight"),
    (r"^blk\.(\d+)\.attn_q\.(weight|bias)$", "model.layers.{0}.self_attn.q_proj.{1}"),
    (r"^blk\.(\d+)\.attn_k\.(weight|bias)$", "model.layers.{0}.self_attn.k_proj.{1}"),
    (r"^blk\.(\d+)\.attn_v\.(weight|bias)$", "model.layers.{0}.self_attn.v_proj.{1}"),
    (r"^blk\.(\d+)\.attn_output\.(weight|bias)$", "model.layers.{0}.self_attn.o_proj.{1}"),
    (r"^blk\.(\d+)\.attn_q_norm\.weight$", "model.layers.{0}.self_attn.q_norm.weight"),
    (r"^blk\.(\d+)\.attn_k_norm\.weight$", "model.layers.{0}.self_attn.k_norm.weight"),
    (r"^blk\.(\d+)\.ffn_gate\.weight$", "model.layers.{0}.mlp.gate_proj.weight"),
    (r"^blk\.(\d+)\.ffn_up\.weight$", "model.layers.{0}.mlp.up_proj.weight"),
    (r"^blk\.(\d+)\.ffn_down\.weight$", "model.layers.{0}.mlp.down_proj.weight"),
    (r"^blk\.(\d+)\.ffn_gate_inp\.weight$", "model.layers.{0}.mlp.gate.weight"),
]
_GGUF_EXPERTS = {"ffn_gate_exps": "gate_proj", "ffn_up_exps": "up_proj", "ffn_down_exps": "down_proj"}
_ROPE_PERMUTED = {"llama", "mistral", "granite", "granitemoe"}   # converters that permute q/k rows


def _ne(t) -> list[int]:
    """GGUF dimensions (innermost first) without the trailing 1s that newer writers pad to 4 dims (dev18)."""
    ne = [int(x) for x in t.shape]
    while len(ne) > 1 and ne[-1] == 1:
        ne.pop()
    return ne


def _unpermute(w: np.ndarray, n_head: int) -> np.ndarray:
    """Inverse of llama.cpp's convert permute (interleaved RoPE -> HF half-split)."""
    shape = w.shape
    return w.reshape(n_head, shape[0] // n_head // 2, 2, *shape[1:]).swapaxes(1, 2).reshape(shape)


class GGUFCheckpoint:
    def __init__(self, path, unpermute: str = "auto"):
        import gguf
        self._gguf = gguf
        self.path = Path(path)
        self.root = self.path.parent
        self.reader = gguf.GGUFReader(str(path))
        f = self.reader.fields
        get = lambda k, d=None: f[k].contents() if k in f else d
        self.arch = get("general.architecture", "llama")
        a = self.arch
        n_head = get(f"{a}.attention.head_count")
        n_kv = get(f"{a}.attention.head_count_kv", n_head)
        self.config = {"architectures": [f"gguf:{a}"], "hidden_size": get(f"{a}.embedding_length"),
                       "num_attention_heads": n_head, "num_key_value_heads": n_kv,
                       "num_hidden_layers": get(f"{a}.block_count"),
                       "intermediate_size": get(f"{a}.feed_forward_length")}
        kl = get(f"{a}.attention.key_length")
        if kl:
            self.config["head_dim"] = kl
        self.permuted = (a in _ROPE_PERMUTED) if unpermute == "auto" else (unpermute == "yes")
        self._t: dict[str, tuple] = {}      # hf name -> (tensor, expert index or None)
        for t in self.reader.tensors:
            name = t.name
            m = re.match(r"^blk\.(\d+)\.(ffn_gate_exps|ffn_up_exps|ffn_down_exps)\.weight$", name)
            if m:
                ne = int(_ne(t)[-1])          # GGUF shape is reversed: [in, out, n_expert]
                for e in range(ne):
                    self._t[f"model.layers.{m.group(1)}.mlp.experts.{e}.{_GGUF_EXPERTS[m.group(2)]}.weight"] = (t, e)
                continue
            for pat, tpl in _GGUF_MAP:
                mm = re.match(pat, name)
                if mm:
                    self._t[tpl.format(*mm.groups())] = (t, None)
                    break
            else:
                self._t[f"gguf.{name}"] = (t, None)      # unknown tensor: still covered as a TENSOR slot

    def names(self):
        return sorted(self._t)

    def origin_hash(self) -> str:
        """SHA-256 of the .gguf file (header, metadata and tensors as distributed)."""
        import hashlib
        h = hashlib.sha256()
        with open(self.path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
        return h.hexdigest()

    def weight_bytes(self) -> int:
        return self.path.stat().st_size

    def __contains__(self, n):
        return n in self._t

    def shape(self, n):
        t, e = self._t[n]
        s = tuple(reversed(_ne(t)))
        return s[1:] if e is not None else s

    def dtype(self, n):
        t, _ = self._t[n]
        return f"GGUF_{t.tensor_type.name}"

    def raw(self, n):
        return self.f32(n)

    def f32(self, n):
        t, e = self._t[n]
        if e is not None:
            # one expert of a stacked tensor: dequantize only its slice, not all experts each time (dev19;
            # OLMoE has 64 experts per tensor)
            ne = _ne(t)                                  # [in, out, n_expert]
            raw = np.asarray(t.data).reshape(ne[2], ne[1], -1)[e]
            a = self._gguf.quants.dequantize(raw, t.tensor_type).astype(np.float32).reshape(ne[1], ne[0])
        else:
            a = self._gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32)
            a = a.reshape(tuple(reversed(_ne(t))))
        if self.permuted and n.endswith(("self_attn.q_proj.weight", "self_attn.q_proj.bias")):
            a = _unpermute(a, self.config["num_attention_heads"])
        elif self.permuted and n.endswith(("self_attn.k_proj.weight", "self_attn.k_proj.bias")):
            a = _unpermute(a, self.config["num_key_value_heads"])
        return np.ascontiguousarray(a)
