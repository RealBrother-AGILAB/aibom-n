"""Verify real, third-party quantized releases against masters minted from the original safetensors.

usage: python bench/real_formats.py MODELS_DIR QMODELS_DIR WORK_DIR > bench/real_formats_results.json
"""
import json, sys, time
from pathlib import Path
from aibom_n import ops
from aibom_n.manifest import generate_key

models, qdir, work = map(Path, sys.argv[1:4]); work.mkdir(parents=True, exist_ok=True)
key = work / "k.pem"; pub = generate_key(key); R = {}
log = lambda *a: print(*a, file=sys.stderr, flush=True)
pk = {}
for name in ("SmolLM2-135M-Instruct", "SmolLM2-135M", "SmolLM-135M"):
    ops.mint(models / name, work / f"{name}.aibom", name, "Apache-2.0", key)
    pk[name] = work / f"{name}.aibom"
KEYS = ("verdict", "exact_slots", "matched_slots", "uncertain_slots", "mismatched_slots", "low_energy_slots",
        "sketch_cosine_min", "sketch_cosine_median", "candidate_dtypes")
cases = [(f"gguf {q}", f"gguf-{q}.gguf", "SmolLM2-135M-Instruct")
         for q in ("f16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q4_0", "IQ4_XS", "Q3_K_M", "Q2_K")]
cases += [
    ("gptq int4 g128 sym (AutoRound)", "HuggingFaceTB_SmolLM2-135M-Instruct-auto_gptq-int4-gs128-sym", "SmolLM2-135M-Instruct"),
    ("gptq int4 g128 asym (AutoRound)", "HuggingFaceTB_SmolLM2-135M-Instruct-auto_gptq-int4-gs128-asym", "SmolLM2-135M-Instruct"),
    ("gptq int2 g128 (AutoGPTQ)", "SmolLM2-135M-Instruct-GPTQ", "SmolLM2-135M-Instruct"),
    ("awq int4 g64 sym", "HuggingFaceTB_SmolLM2-135M-Instruct-auto_awq-int4-gs64-sym", "SmolLM2-135M-Instruct"),
    ("awq int4 g64 asym", "HuggingFaceTB_SmolLM2-135M-Instruct-auto_awq-int4-gs64-asym", "SmolLM2-135M-Instruct"),
    ("base: gptq int4 g128 sym", "HuggingFaceTB_SmolLM2-135M-auto_gptq-int4-gs128-sym", "SmolLM2-135M"),
    ("base: awq int4 g64 sym", "HuggingFaceTB_SmolLM2-135M-auto_awq-int4-gs64-sym", "SmolLM2-135M"),
    # cross checks
    ("Instruct Q4_K_M vs BASE package", "gguf-Q4_K_M.gguf", "SmolLM2-135M"),
    ("Instruct Q4_K_M vs SmolLM-135M package", "gguf-Q4_K_M.gguf", "SmolLM-135M"),
]
for label, path, master in cases:
    t = time.time()
    v = ops.verify(qdir / path, pk[master], pub)
    R[label] = {"master": master, **{k: v.get(k) for k in KEYS}, "seconds": round(time.time() - t, 1)}
    log(label, R[label]["verdict"], R[label]["mismatched_slots"], R[label]["sketch_cosine_median"])
print(json.dumps(R, indent=1))
