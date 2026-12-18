"""Compare next-token logits of two checkpoints (fp32) on fixed random token ids: function preservation check.
usage: python bench/sec2_funcheck.py A_DIR B_DIR [N_TOKENS] [bf16]"""
import json, sys
import torch
from transformers import AutoModelForCausalLM
a, b = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 64
dt = torch.bfloat16 if (len(sys.argv) > 4 and sys.argv[4] == "bf16") else torch.float32
torch.manual_seed(20261215)
ma = AutoModelForCausalLM.from_pretrained(a, torch_dtype=dt)
ids = torch.randint(0, ma.config.vocab_size, (2, n))
with torch.no_grad():
    la = ma(ids).logits.float()
del ma
mb = AutoModelForCausalLM.from_pretrained(b, torch_dtype=dt)
with torch.no_grad():
    lb = mb(ids).logits.float()
print(json.dumps({"max_abs_logit_diff": float((la - lb).abs().max()), "logit_scale": float(la.abs().max()),
                  "top1_agree": float((la.argmax(-1) == lb.argmax(-1)).float().mean())}))
