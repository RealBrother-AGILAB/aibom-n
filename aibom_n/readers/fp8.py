from __future__ import annotations

import numpy as np

from .base import QuantView, round_bf16


def _blocks(w: np.ndarray, s: np.ndarray, b0: int, b1: int) -> np.ndarray:
    """w [out, in] float32, s [ceil(out/b0), ceil(in/b1)] -> w * s expanded over blocks (edge blocks clipped)."""
    out, inn = w.shape
    full = np.repeat(np.repeat(s.astype(np.float32), b0, axis=0), b1, axis=1)[:out, :inn]
    return w * full


class Fp8Native(QuantView):
    """quant_method "fp8": weight float8_e4m3fn [out, in], weight_scale_inv float32 per block (DeepSeek/Qwen style)."""

    def _plan(self):
        bs = self.qc.get("weight_block_size") or [128, 128]
        self.b0, self.b1 = int(bs[0]), int(bs[1])
        q = {}
        for n in self.ck.names():
            if n.endswith(".weight") and n + "_scale_inv" in self.ck and self.ck.dtype(n).startswith("F8"):
                q[n] = (self.ck.shape(n), f"FP8_E4M3_BLOCK{self.b0}x{self.b1}", [n + "_scale_inv"])
        return q

    def _deq(self, n):
        w = self.ck.f32(n)
        s = self.ck.f32(n + "_scale_inv")
        if s.size == 1:
            return w * s.reshape(())
        return _blocks(w, s, self.b0, self.b1)


class Fp8CompressedTensors(QuantView):
    """compressed-tensors float-quantized: weight float8 + weight_scale ([out,1] channel, [1] tensor, or blocks)."""

    def _plan(self):
        grp = next(iter((self.qc.get("config_groups") or {}).values()), {})
        bsz = (grp.get("weights") or {}).get("block_structure")
        self.block = [int(x) for x in bsz] if bsz else None
        q = {}
        for n in self.ck.names():
            sn = n[: -len(".weight")] + ".weight_scale" if n.endswith(".weight") else None
            if sn and sn in self.ck and self.ck.dtype(n).startswith("F8"):
                ss = self.ck.shape(sn)
                kind = "TENSOR" if int(np.prod(ss)) == 1 else ("CHANNEL" if len(ss) == 2 and ss[1] == 1 else "BLOCK")
                q[n] = (self.ck.shape(n), f"FP8_E4M3_{kind}", [sn])
        return q

    def _deq(self, n):
        sn = n[: -len(".weight")] + ".weight_scale"
        w = self.ck.f32(n)
        s = self.ck.f32(sn)
        if s.size == 1:
            v = w * s.reshape(())
        elif s.ndim == 2 and s.shape[1] == 1 and s.shape[0] == w.shape[0]:
            v = w * s
        else:
            b0, b1 = self.block or (-(-w.shape[0] // s.shape[0]), -(-w.shape[1] // s.shape[1]))
            v = _blocks(w, s, b0, b1)
        # compressed-tensors decompression returns the scale's dtype; a BF16 scale gives BF16 weights
        return round_bf16(v) if self.ck.dtype(sn) == "BF16" else v
