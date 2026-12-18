"""RKR1 R-1 / R-2 (pre-registration sha256 ba929c11...): verify 30 random public Rekor entries and 120 tampered copies.
Read-only: nothing is written to the log. usage: python bench/rkr1_run.py OUT.json"""
import base64, copy, hashlib, json, random, sys, time
from collections import Counter
from aibom_n import rekor
out = sys.argv[1]
pub = rekor.public_key()
info = rekor._get(f"{rekor.PUBLIC}/api/v1/log").json()
total = info["treeSize"] + sum(s["treeSize"] for s in info.get("inactiveShards", []))
idx = sorted(random.Random(20261215).sample(range(total), 30))
res = {"rekor_pubkey_sha256": hashlib.sha256(pub).hexdigest(), "global_size_at_run": total, "indices": idx, "entries": [], "tamper": []}
def flip_hex(h):
    b = bytearray(bytes.fromhex(h)); b[0] ^= 1; return b.hex()
for i in idx:
    for t in range(3):
        try:
            u, e = rekor.get_entry(log_index=i); break
        except Exception as ex:
            if t == 2: raise
            time.sleep(3)
    t0 = time.time(); r = rekor.verify_entry(u, e, pub); r["seconds"] = round(time.time() - t0, 4)
    res["entries"].append(r)
    tam = {}
    e1 = copy.deepcopy(e); hs = e1["verification"]["inclusionProof"]["hashes"]
    if hs: hs[len(hs) // 2] = flip_hex(hs[len(hs) // 2])
    else: e1["verification"]["inclusionProof"]["rootHash"] = flip_hex(e1["verification"]["inclusionProof"]["rootHash"])
    tam["proof_hash"] = rekor.verify_entry(u, e1, pub)["ok"]
    e2 = copy.deepcopy(e); b = bytearray(base64.b64decode(e2["body"])); b[len(b) // 2] ^= 1
    e2["body"] = base64.b64encode(bytes(b)).decode()
    tam["body"] = rekor.verify_entry(u, e2, pub)["ok"]
    e3 = copy.deepcopy(e); cp = e3["verification"]["inclusionProof"]["checkpoint"].split("\n")
    rb = bytearray(base64.b64decode(cp[2])); rb[0] ^= 1; cp[2] = base64.b64encode(bytes(rb)).decode()
    e3["verification"]["inclusionProof"]["checkpoint"] = "\n".join(cp)
    tam["checkpoint_root"] = rekor.verify_entry(u, e3, pub)["ok"]
    e4 = copy.deepcopy(e); e4["integratedTime"] += 1
    tam["set_time"] = rekor.verify_entry(u, e4, pub)["ok"]
    res["tamper"].append(tam)
    print(i, r["ok"], r["kind"], tam, flush=True)
res["R-1"] = all(r["ok"] for r in res["entries"]) and len(res["entries"]) == 30
res["R-2"] = all(not v for t in res["tamper"] for v in t.values()) and sum(len(t) for t in res["tamper"]) == 120
res["kinds"] = Counter(r["kind"] for r in res["entries"])
res["tree_sizes"] = Counter(r["tree_size"] for r in res["entries"])
res["seconds_median"] = sorted(r["seconds"] for r in res["entries"])[15]
res["R-3"] = "보류(대표 승인 대기 — 공개 로그 등록은 지울 수 없음)"
json.dump(res, open(out, "w"), indent=1)
print("R-1", res["R-1"], "R-2", res["R-2"], dict(res["kinds"]))
