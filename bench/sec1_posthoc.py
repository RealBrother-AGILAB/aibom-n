"""SEC1 post-hoc (사후, after the fixed gates were judged): C-1 and C-2 again with the two definition fixes
(provenance fields out of config hashes; GGUF unused padding tokens out of the vocabulary)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import importlib
from sec1_hub import gguf_head, hub_source
from aibom_n import components as C

master, work = Path(sys.argv[1]), Path(sys.argv[2])
m = C.collect_path(master)
R = {"note": "사후: 고정 기준으로 판정한 뒤 정의 2건을 고쳐 다시 잰 값. 판정은 바꾸지 않는다", "C-1": {}, "C-2": {}}
for k in ("M1", "M2", "M3", "M5"):
    d = C.diff(m, C.collect_path(work / k))
    R["C-1"][k] = {x: d[x] for x in ("changed", "added", "removed", "warnings")}
for repo in ("Qwen/Qwen2.5-1.5B-Instruct-AWQ", "Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4", "Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int8"):
    s, i = hub_source(repo)
    d = C.diff(m, C.collect(s), ["tokenizer_vocab", "tokenizer_merges", "special_tokens", "chat_template", "generation_config"])
    R["C-2"][repo] = {x: d[x] for x in ("changed", "added", "removed", "warnings", "outside")}
g = C.collect_gguf(C.gguf_metadata(gguf_head("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf",
                                             "91cad51170dc346986eccefdc2dd33a9da36ead9")))
d = C.diff(m, g, ["tokenizer_vocab", "tokenizer_merges", "chat_template"])
R["C-2"]["N4 GGUF q4_k_m"] = {x: d[x] for x in ("changed", "added", "removed", "warnings")}
old = C.collect(hub_source("Qwen/Qwen2.5-1.5B-Instruct", "b9d14db30f")[0])
R["C-2"]["N4 GGUF q4_k_m"]["template_equals_master_revision_b9d14db3"] = g["chat_template"]["hash"] == old["chat_template"]["hash"]
json.dump(R, open(Path(__file__).with_name("sec1_posthoc_results.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(R, ensure_ascii=False)[:1500])
