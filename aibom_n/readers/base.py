from __future__ import annotations

import numpy as np

from ..tensors import Checkpoint


def round_bf16(x: np.ndarray) -> np.ndarray:
    """float32 -> nearest-even bfloat16 value, kept in float32 (what torch's .to(torch.bfloat16) gives)."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    return r.view(np.float32)


class QuantView:
    """Checkpoint interface over a quantized safetensors checkpoint. Subclasses define `_plan()` returning
    {logical name: (shape, dtype label, aux tensor names)} and `_deq(name)`; every other tensor passes through."""

    label = "QUANT"

    def __init__(self, ck: Checkpoint, qc: dict | None = None):
        self.ck, self.qc = ck, qc or {}
        self.config, self.root = dict(ck.config), ck.root
        self._q = self._plan()
        aux = {a for _, _, ax in self._q.values() for a in ax} | set(self._extra_derived())
        self._aux = aux
        self._names = sorted(set(self._q) | {n for n in ck.names() if n not in aux and n not in self._q})

    # -- to implement
    def _plan(self) -> dict:
        raise NotImplementedError

    def _deq(self, name: str) -> np.ndarray:
        raise NotImplementedError

    def _extra_derived(self) -> list[str]:
        """Activation / KV-cache scales and the like: kept by runtimes, not weights of the master."""
        return [n for n in self.ck.names() if n.endswith((".input_scale", ".input_global_scale", ".k_scale",
                                                            ".v_scale", ".output_scale", ".weight_zero_point"))]

    # -- interface
    def names(self):
        return self._names

    def derived(self) -> list[str]:
        return sorted(self._aux)

    def __contains__(self, n):
        return n in set(self._names)

    def shape(self, n):
        return tuple(self._q[n][0]) if n in self._q else self.ck.shape(n)

    def dtype(self, n):
        return self._q[n][1] if n in self._q else self.ck.dtype(n)

    def f32(self, n):
        return self._deq(n) if n in self._q else self.ck.f32(n)

    def raw(self, n):
        return self.f32(n)

    def origin_hash(self) -> str:
        return self.ck.origin_hash()

    def weight_bytes(self) -> int:
        return self.ck.weight_bytes()
