"""PREC1 P-1: our dequantization vs the pre-registered reference implementations, 20 random quantized tensors per
format (seed 20261215; all if fewer). Gate: max|ours - ref| <= 1e-6 * max|ref| for every tensor.
usage: python bench/prec1_p1.py MODELS_DIR OUT.json"""
import json, random, sys
from pathlib import Path

import numpy as np
import torch

from aibom_n.readers import Fp8CompressedTensors, Fp8Native, Mxfp4GptOss, Nvfp4CompressedTensors, Nvfp4ModelOpt, _qc
from aibom_n.tensors import Checkpoint

M, out = Path(sys.argv[1]), Path(sys.argv[2])


def t(ck, n):
    """torch tensor with the stored dtype (float8 / uint8 / bf16 kept)."""
    from safetensors import safe_open
    f = ck._index[n][0]
    with safe_open(str(f), "pt") as sf:
        return sf.get_tensor(n)


def ref_fp8_native(ck, view, n):
    from transformers.integrations.finegrained_fp8 import _dequantize_fp8_weight
    return _dequantize_fp8_weight(t(ck, n), t(ck, n + "_scale_inv"), [view.b0, view.b1], torch.float32).numpy()


def _scheme(qc):
    from compressed_tensors.quantization import QuantizationScheme
    g = next(iter(qc["config_groups"].values()))
    return QuantizationScheme(targets=g.get("targets") or ["Linear"], weights=g["weights"])


def ref_ct_fp8(ck, view, n):
    from compressed_tensors.compressors.naive_quantized.base import FloatQuantizationCompressor
    p = n[: -len(".weight")]
    sd = {"weight": t(ck, n), "weight_scale": t(ck, p + ".weight_scale")}
    return FloatQuantizationCompressor.decompress(sd, _scheme(view.qc))["weight"].float().numpy()


def ref_ct_nvfp4(ck, view, n):
    from compressed_tensors.compressors.nvfp4.base import NVFP4PackedCompressor
    p = n[: -len(".weight")]
    sd = {k: t(ck, p + "." + k) for k in ("weight_packed", "weight_scale", "weight_global_scale")}
    return NVFP4PackedCompressor.decompress(sd, _scheme(view.qc))["weight"].float().numpy()


def ref_modelopt(ck, view, n):
    from modelopt.torch.quantization.qtensor import NVFP4QTensor
    w = t(ck, n)
    shape = (w.shape[0], w.shape[1] * 2)
    q = NVFP4QTensor(torch.Size(shape), torch.float32, w)
    return q.dequantize(dtype=torch.float32, scale=t(ck, n + "_scale"), double_scale=t(ck, n + "_scale_2"),
                        block_sizes={-1: 16}).numpy()


def ref_mxfp4(ck, view, n):
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors
    return convert_moe_packed_tensors(t(ck, n + "_blocks"), t(ck, n + "_scales"), dtype=torch.float32).numpy()


CASES = [("FP8 native", "fp8", Fp8Native, ref_fp8_native), ("FP8 CT channel", "ctch", Fp8CompressedTensors, ref_ct_fp8),
         ("FP8 CT block", "ctblk", Fp8CompressedTensors, ref_ct_fp8), ("NVFP4 ModelOpt", "nvmo", Nvfp4ModelOpt, ref_modelopt),
         ("NVFP4 CT", "nvct", Nvfp4CompressedTensors, ref_ct_nvfp4),
         ("MXFP4 gpt-oss", "gptoss/model-00002-of-00002.safetensors", Mxfp4GptOss, ref_mxfp4)]
only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
res = json.loads(out.read_text()) if (only and out.exists()) else {}
for label, d, cls, ref in CASES:
    if only and label not in only:
        continue
    ck = Checkpoint(M / d)
    qc = _qc(ck) if (M / d).is_dir() else json.loads((M / "gptoss" / "config.json").read_text()).get("quantization_config", {})
    view = cls(ck, qc)
    names = sorted(view._q)
    pick = sorted(random.Random(20261215).sample(names, min(20, len(names))))
    rows, worst = [], 0.0
    for n in pick:
        if cls is Mxfp4GptOss:                       # expert by expert: the whole tensor in fp32 twice does not fit
            from transformers.integrations.mxfp4 import convert_moe_packed_tensors
            e = view._q[n][0][0]
            B, S = t(ck, n + "_blocks"), t(ck, n + "_scales")
            d_, m_ = 0.0, 0.0
            for i in range(e):
                a = view.expert(n, i)
                b = convert_moe_packed_tensors(B[i:i + 1].clone(), S[i:i + 1].clone(), dtype=torch.float32).numpy()[0]
                assert a.shape == b.shape, (n, a.shape, b.shape)
                d_ = max(d_, float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))))
                m_ = max(m_, float(np.max(np.abs(b))))
            rows.append({"tensor": n, "shape": list(view._q[n][0]), "max_abs_diff": d_, "max_abs_ref": m_, "ok": d_ <= 1e-6 * m_})
            worst = max(worst, d_ / m_ if m_ else d_)
            continue
        a = view.f32(n)
        b = ref(ck, view, n)
        assert a.shape == b.shape, (n, a.shape, b.shape)
        d_ = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
        m_ = float(np.max(np.abs(b)))
        rows.append({"tensor": n, "shape": list(a.shape), "max_abs_diff": d_, "max_abs_ref": m_, "ok": d_ <= 1e-6 * m_})
        worst = max(worst, d_ / m_ if m_ else d_)
    res[label] = {"quantized_tensors": len(names), "checked": len(pick), "all_ok": all(r["ok"] for r in rows),
                  "worst_rel": worst, "rows": rows}
    print(label, len(pick), res[label]["all_ok"], worst, flush=True)
res["pass"] = all(v["all_ok"] for v in res.values() if isinstance(v, dict))
out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
print("P-1", res["pass"])
