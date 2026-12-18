"""Perplexity on the first N tokens of wikitext-2-raw-v1 test (windows of 1024, BF16 compute).
A quantized checkpoint (FP8 etc.) is first written as a dequantized BF16 copy through aibom_n.readers.
usage: python bench/sec2_ppl.py MODEL_DIR TOKENIZER_DIR [N_TOKENS]"""
import json, math, shutil, sys, tempfile
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from aibom_n.formats import open_model

model, tok_dir = Path(sys.argv[1]), Path(sys.argv[2])
N = int(sys.argv[3]) if len(sys.argv) > 3 else 4096
tmp = None
cfg = json.loads((model / "config.json").read_text())
if "quantization_config" in cfg:
    tmp = Path(tempfile.mkdtemp(prefix="deq_", dir="/home/claude/sec2"))
    ck = open_model(model)
    buf, i = {}, 0
    for n in ck.names():
        buf[n] = torch.from_numpy(np.ascontiguousarray(ck.f32(n), np.float32)).to(torch.bfloat16)
    save_file(buf, str(tmp / "model.safetensors"), metadata={"format": "pt"})
    del buf
    cfg.pop("quantization_config")
    (tmp / "config.json").write_text(json.dumps(cfg))
    model = tmp
tok = AutoTokenizer.from_pretrained(tok_dir)
text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
ids = tok(text, return_tensors="pt").input_ids[0, :N]
m = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16)
m.eval()
nll, cnt = 0.0, 0
with torch.no_grad():
    for a in range(0, N, 1024):
        x = ids[a:a + 1024][None]
        out = m(x, labels=x)
        nll += out.loss.float().item() * (x.shape[1] - 1)
        cnt += x.shape[1] - 1
if tmp:
    shutil.rmtree(tmp)
print(json.dumps({"tokens": int(cnt), "nll": nll / cnt, "ppl": math.exp(nll / cnt)}))
