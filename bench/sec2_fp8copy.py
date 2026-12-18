"""Plain FP8 block (128x128) release of a Llama-family BF16 checkpoint (no attack): baseline for SEC2 records.
usage: python bench/sec2_fp8copy.py MASTER OUT"""
import json, math, shutil, sys
from pathlib import Path
import numpy as np, torch
from safetensors.torch import save_file
from aibom_n.formats import open_model
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
shutil.rmtree(dst, ignore_errors=True); dst.mkdir(parents=True)
ck = open_model(src)
LIN = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
buf, files, wmap, size = {}, [], {}, 0
def flush():
    global buf, size
    if buf:
        f = f"model-{len(files)+1:05d}.safetensors"; save_file(buf, str(dst / f), metadata={"format": "pt"})
        files.append(f); wmap.update({n: f for n in buf}); buf, size = {}, 0
def add(n, t):
    global size
    buf[n] = t.contiguous(); size += t.numel() * t.element_size()
    if size > (1 << 30): flush()
for n in ck.names():
    w = ck.f32(n)
    if n.endswith(".weight") and any(x in n for x in LIN):
        t = torch.from_numpy(np.ascontiguousarray(w, np.float32)); o, i = t.shape
        bo, bi = math.ceil(o / 128), math.ceil(i / 128)
        pad = torch.zeros(bo * 128, bi * 128); pad[:o, :i] = t
        blk = pad.reshape(bo, 128, bi, 128); s = (blk.abs().amax(dim=(1, 3)) / 448.0).clamp(min=1e-12)
        add(n, (blk / s[:, None, :, None]).reshape(bo * 128, bi * 128)[:o, :i].to(torch.float8_e4m3fn))
        add(n + "_scale_inv", s.float())
    else:
        add(n, torch.from_numpy(np.ascontiguousarray(w, np.float32)).to(torch.bfloat16))
flush()
(dst / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}))
c = json.loads((src / "config.json").read_text())
c["quantization_config"] = {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic", "weight_block_size": [128, 128]}
(dst / "config.json").write_text(json.dumps(c, indent=1)); print("written", dst)
