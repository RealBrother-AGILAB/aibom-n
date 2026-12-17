from __future__ import annotations

import numpy as np

from .base import QuantView, round_bf16

# e2m1 code points: sign bit 3, then exponent 2 bits, mantissa 1 bit
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], np.float32)


def unpack_e2m1(packed: np.ndarray) -> np.ndarray:
    """uint8 [..., k] -> float32 [..., 2k]; the low nibble is the even element, the high nibble the odd one."""
    p = np.asarray(packed, dtype=np.uint8)
    out = np.empty(p.shape[:-1] + (p.shape[-1] * 2,), np.float32)
    out[..., 0::2] = E2M1[p & 0x0F]
    out[..., 1::2] = E2M1[p >> 4]
    return out


def _grouped(vals: np.ndarray, scale: np.ndarray, g: int) -> np.ndarray:
    """vals [out, in], scale [out, in/g] -> vals * scale per group of g columns."""
    out, inn = vals.shape
    return (vals.reshape(out, inn // g, g) * scale.reshape(out, inn // g, 1)).reshape(out, inn)


class Nvfp4ModelOpt(QuantView):
    """ModelOpt NVFP4: weight uint8 [out, in/2], weight_scale e4m3 [out, in/16], weight_scale_2 fp32 (per tensor).
    value = e2m1 * float(weight_scale) * weight_scale_2."""

    group = 16

    def _plan(self):
        q = {}
        for n in self.ck.names():
            if n.endswith(".weight") and n + "_scale_2" in self.ck and self.ck.dtype(n) == "U8":
                o, h = self.ck.shape(n)
                q[n] = ((o, h * 2), "NVFP4", [n + "_scale", n + "_scale_2"])
        return q

    def _deq(self, n):
        v = unpack_e2m1(self.ck.raw(n))
        s = self.ck.f32(n + "_scale") * self.ck.f32(n + "_scale_2").reshape(())
        return _grouped(v, s, self.group)


class Nvfp4CompressedTensors(QuantView):
    """compressed-tensors nvfp4-pack-quantized: weight_packed uint8 [out, in/2], weight_scale e4m3 [out, in/16],
    weight_global_scale fp32 [1]. value = bf16(e2m1 * (float(weight_scale) / weight_global_scale)), as decompressed."""

    group = 16

    def _plan(self):
        q = {}
        for n in self.ck.names():
            if n.endswith(".weight_packed"):
                p = n[: -len(".weight_packed")]
                o, h = self.ck.shape(n)
                q[p + ".weight"] = ((o, h * 2), "NVFP4", [n, p + ".weight_scale", p + ".weight_global_scale"])
        return q

    def _deq(self, n):
        p = n[: -len(".weight")]
        v = unpack_e2m1(self.ck.raw(p + ".weight_packed"))
        s = self.ck.f32(p + ".weight_scale") / self.ck.f32(p + ".weight_global_scale").reshape(())
        # compressed-tensors unpacks to BF16 by default and casts the product back to it
        return round_bf16(_grouped(v, s, self.group))


class Mxfp4GptOss(QuantView):
    """gpt-oss MXFP4: X_blocks uint8 [E, out, G, 16] and X_scales uint8 [E, out, G] (E8M0, bias 127), 32 values per
    block. Exposed as X float32 [E, in, out] (G*32 = in), the layout of the BF16 GptOss checkpoints."""

    def _plan(self):
        q = {}
        for n in self.ck.names():
            if n.endswith("_blocks") and n[:-7] + "_scales" in self.ck:
                base = n[:-7]
                e, o, g, b = self.ck.shape(n)
                q[base] = ((e, g * b * 2, o), "MXFP4", [n, base + "_scales"])
        return q

    def expert(self, n, i) -> np.ndarray:
        """Expert i of X as float32 [in, out]."""
        blk = self.ck.raw(n + "_blocks")[i]
        sc = np.asarray(self.ck.raw(n + "_scales")[i]).astype(np.int32) - 127
        o, g, b = blk.shape
        v = unpack_e2m1(np.asarray(blk)).reshape(o, g, b * 2)      # [out, G, 32]
        return np.ldexp(v, sc[:, :, None]).reshape(o, g * b * 2).T

    def _deq(self, n):
        e, inn, o = self._q[n][0]
        out = np.empty((e, inn, o), np.float32)
        for i in range(e):                                # one expert at a time keeps memory to one [in, out]
            out[i] = self.expert(n, i)
        return out
