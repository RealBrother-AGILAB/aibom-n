"""Readers for new low-precision release formats, shared by AIBOM-N and gmauto.

Each reader wraps a safetensors checkpoint and exposes the master's tensor names and shapes with float32
dequantized values; scale / block / activation-scale tensors are hidden and listed as derived. Formats:

* FP8 block, native (quant_method "fp8", weight_scale_inv per 128x128 block)       -> fp8.Fp8Native
* FP8 compressed-tensors (weight_scale per channel, per block or per tensor)          -> fp8.Fp8CompressedTensors
* NVFP4 ModelOpt (packed e2m1, e4m3 scale per 16, fp32 weight_scale_2)               -> fp4.Nvfp4ModelOpt
* NVFP4 compressed-tensors (weight_packed, weight_scale, weight_global_scale)         -> fp4.Nvfp4CompressedTensors
* MXFP4 gpt-oss (*_blocks, *_scales E8M0 per 32)                                      -> fp4.Mxfp4GptOss

Usage (gmauto or anything else): `from aibom_n.readers import open_quantized; ck = open_quantized(dir)`;
`ck.names()`, `ck.shape(n)`, `ck.f32(n)`, `ck.derived()`.
"""
from __future__ import annotations

import json

from ..tensors import Checkpoint
from .base import QuantView
from .fp4 import Mxfp4GptOss, Nvfp4CompressedTensors, Nvfp4ModelOpt
from .fp8 import Fp8CompressedTensors, Fp8Native

__all__ = ["detect", "open_quantized", "QuantView", "Fp8Native", "Fp8CompressedTensors", "Nvfp4ModelOpt",
           "Nvfp4CompressedTensors", "Mxfp4GptOss"]


def _qc(ck: Checkpoint) -> dict:
    qc = dict(ck.config.get("quantization_config") or {})
    hq = (getattr(ck, "extra_json", None) or {}).get("hf_quant_config.json")
    p = ck.root / "hf_quant_config.json" if ck.root is not None else None
    if hq is None and p is not None and p.exists():
        hq = json.loads(p.read_text(encoding="utf-8"))
    if hq is not None:
        qc.setdefault("quant_algo", (hq.get("quantization") or {}).get("quant_algo"))
        qc.setdefault("producer", hq.get("producer"))
    return qc


def detect(ck: Checkpoint):
    """The reader class for this checkpoint, or None when it is not one of these formats."""
    qc = _qc(ck)
    names = set(ck.names())
    method = str(qc.get("quant_method") or "").lower()
    algo = str(qc.get("quant_algo") or "").upper()
    if method == "mxfp4" or any(n.endswith("_blocks") and n[:-7] + "_scales" in names for n in names):
        return Mxfp4GptOss
    if any(n.endswith(".weight_packed") for n in names) and any(n.endswith(".weight_global_scale") for n in names):
        return Nvfp4CompressedTensors
    if algo == "NVFP4" or (any(n.endswith(".weight_scale_2") for n in names)):
        return Nvfp4ModelOpt
    if method == "fp8" or any(n.endswith(".weight_scale_inv") for n in names):
        return Fp8Native
    if method == "compressed-tensors" and any(ck.dtype(n).startswith("F8") for n in names if n.endswith(".weight")):
        return Fp8CompressedTensors
    return None


def open_quantized(path):
    ck = Checkpoint(path)
    cls = detect(ck)
    return cls(ck, _qc(ck)) if cls else ck
