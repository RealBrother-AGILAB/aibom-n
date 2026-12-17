# Benchmark: real checkpoints

Reproduce: download `HuggingFaceTB/SmolLM2-135M`, `HuggingFaceTB/SmolLM2-135M-Instruct`,
`HuggingFaceTB/SmolLM-135M` and `EleutherAI/pythia-14m` (config.json + model.safetensors) into one folder, then

```
python bench/scenarios.py MODELS_DIR WORK_DIR > bench/results.json
python bench/sketch_study.py MODELS_DIR/SmolLM2-135M instruct=MODELS_DIR/SmolLM2-135M-Instruct smollm1=MODELS_DIR/SmolLM-135M
```

Raw numbers: [bench/results.json](../bench/results.json). Machine: 2 CPU cores, 7 GB RAM, no GPU.
Run date: 2026-12-09.

## Minting

| Model | Slots | Ledger B/slot | Ledger / weights | Time |
| --- | --- | --- | --- | --- |
| SmolLM2-135M (BF16), with sketch | 46,502 | 38.75 | 0.67% | 5.6 s |
| SmolLM2-135M, without sketch | 46,502 | 8.62 | 0.149% | 0.9 s |
| pythia-14m (F16), with sketch | 3,136 | 39.69 | 0.442% | 1.5 s |

The ledger-to-weights ratio falls as FFN width grows, because bytes per slot stay fixed while each slot
holds more parameters. OLMoE-1B-7B is measured below. Llama-2-7B (about 354k slots) is an estimate:
about 14 MB with sketches, around 0.1% of 13.5 GB.

## Tier 2: re-quantized copies

Quantize-dequantize of every 2-D weight; 1-D tensors cast to BF16.

| Scheme | Verdict | Matched | Mismatched | Min cosine | Median cosine |
| --- | --- | --- | --- | --- | --- |
| bf16 | exact | 46,502 | 0 | 1.0 | 1.0 |
| fp8_e4m3 | requantized | 46,502 | 0 | 0.9981 | 0.9996 |
| int4_g128 | requantized | 46,502 | 0 | 0.8469 | 0.991 |
| int4_g32 | requantized | 46,502 | 0 | 0.9744 | 0.9951 |
| int4_asym_g128 | requantized | 46,502 | 0 | 0.9324 | 0.9933 |

## Special tokens by meaning, gpt-oss experts, invariant v2, Rekor (dev11)

Run date 2026-12-15; four pre-registrations (SEC1b `381397ad…`, GOSS1 `84f32c70…`, SCL1 `ef6384dd…`, RKR1 `ba929c11…`).

**SEC1b.** Master Qwen2.5-1.5B-Instruct. Tamper cases M1–M9 are all caught (M6 eos change, M7 new special token, M8
renamed added token, M9 bos newly prepended); representation-only variants N5–N8 (special_tokens_map.json added,
decoder dropped, pad changed, padding-only token added) raise no SPECIAL_TOKENS_CHANGED. On a new sample of 197 Hub
repos tagged with the master as base model, the rule v1 warns on 190, v2 on 42: 24 of those have no tokenizer
files at all (the pre-registered fallback to v1 still warns there; gate B-4 not met), 15 are GGUFs whose converter marks
the FIM / repo tokens as control, 2 add `<img>` tokens, 1 drops tokens. The official GGUF also differs only in that
FIM marking and its template.

**GOSS1.** openai/gpt-oss-20b (MXFP4): 20,914,757,184 parameters, every one in exactly one slot; per layer 32 × 2,880
expert neurons, 32 router rows, 64 heads (with sinks), 8 KV groups. Mint 426.4 s, 2,215,185 slots,
ledger 0.626% of the weights, peak 5.224 GB; verify of the same checkpoint: exact. One flipped nibble in
expert 17 of layer 5 is reported as exactly `ffn/L5/B17/U500`. Verify of a 20B model takes ~6 min and ~3.6 GB when run
on its own (two in-harness runs were killed for memory; see the dev log).

**SCL1.** Qwen2.5-1.5B-Instruct copies with neuron up/down rescaling, per-group q/k rescaling and v/o change of basis
(A5), alone and with rotation and permutation: v2 distance 6.0e-05 and 5.1e-05 (v1: 0.31 and
0.30, i.e. "different"). Rotated / permuted copies stay ≤ 4.7e-5. PolyPythias pairs: v2 0.088–0.563.

**RKR1.** 30 random public Rekor entries (dsse, hashedrekord) verify offline (inclusion, checkpoint, SET); all 120
tampered copies are rejected; median 0.7 ms per entry. Submitting (approved, Rekor staging, dev12): a signed
SmolLM2-135M test package entered as a DSSE entry (staging index 57340739); the package, and the entry fetched back
from the log, verify; a copy with a changed manifest and a copy re-signed with another key are rejected. Staging
refused the originally planned `rekord` kind.

## Adversarial robustness (SEC2, dev10)

Pre-registered (sha256 `bf259ca3…`). Master `Qwen/Qwen2.5-1.5B-Instruct@989aa7980e`. Scripts `bench/sec2_*.py`
(the A1 attack script is kept out of the public cut). Run date 2026-12-15.

**Public-sketch evasion (A1) and the keyed sketch.** 2,509 of 250,880 FFN slots (1%) were replaced by a same-layer
donor neuron inside the null space of the public projection, norm kept (cosine between old and new slot vector:
median 0.010); then every linear weight was written as FP8 block. Public `verify`:
verdict `requantized`, 251,330 of 251,330 slots matched, 0 flagged; the attacked
slots kept a public cosine of 0.998 or more. `verify-keyed`: all 2,509 attacked slots flagged
(keyed cosine median 0.013, max 0.520), 0 of 248,821 other slots flagged.
Perplexity on the first 4,096 wikitext-2 test tokens: master 10.78, plain FP8 10.82, A1 11.48.

If keyed sketches were published, least squares on SmolLM2-135M FFN slots recovers the secret projection's signs:
84% from 864 rows, 65% from 1,728 (= dimension), 100% from 3,456 or more. Hence keyed values stay with the issuer.

**Rotation / permutation (A2, A3).** Invariant fingerprint distance to the master (threshold 0.0018):

| Copy | Distance | Verdict |
| --- | --- | --- |
| A2 rotation (BF16) | 4.24e-05 | same |
| A3 permutation (BF16) | 0.00e+00 | same |
| A2+A3 (BF16) | 4.25e-05 | same |
| A2 rotation (float32) | 2.88e-07 | same |
| SmolLM2-135M ~ SmolLM2-135M-Instruct | 6.10e-03 | different |

Twelve independently trained PolyPythias pairs (pythia-160m seed 0 vs 1–9, pythia-410m seed 0 vs 1–3):
0.066, 0.064, 0.052, 0.080, 0.067, 0.075, 0.073, 0.087, 0.066, 0.041, 0.045, 0.433 — all different (min 0.041). The ordinary slot `verify` cannot match a rotated copy at all.

**Transparency log (A4).** Genuine packages (Qwen master, SmolLM2-135M) pass in a 33-entry log. A re-signed manifest
with the genuine proof kept (A4a) fails on manifest hash and issuer key; a proof from the attacker's own log (A4b)
fails on the tree-head key. A re-signed package entered in the real log (A4c) has a valid proof but is reported as an
issuer conflict, with the genuine issuer first.

**Cost.** Mint of the 1.5B master, medians of 3: no sketch 11.88 s, public sketch 49.84 s, public + keyed
77.63 s: the keyed sketch adds 0.73× the cost of the public sketch.

## New precision formats (PREC1, dev9)

Pre-registered (sha256 `a61ceb5e…`). Master `Qwen/Qwen3-0.6B@c1899de289`; releases `Qwen/Qwen3-0.6B-FP8@e5be080333`,
`RedHatAI/Qwen3-0.6B-FP8-dynamic@8eb99fdb78`, `RedHatAI/Qwen3-0.6B-FP8-block@c12da7f96b`,
`NVFP4/Qwen3-0.6B-FP4@c035dfb93a`, `kaitchup/Qwen3-0.6B-NVFP4@5576beb9b8`; MXFP4 from `openai/gpt-oss-20b@6cee5e81ee`
(shard 2 of 2); memory on `nvidia/Qwen3-8B-FP4@ccd10a893c`. Scripts: `bench/prec1_p1.py`, `bench/prec1_p23.py`,
`bench/prec1_p4.py`. Run date 2026-12-15.

Reading accuracy against the reference libraries (transformers finegrained_fp8 and mxfp4, compressed-tensors 0.20.1,
nvidia-modelopt), random quantized tensors (seed 20261215). Gate: max|ours − ref| ≤ 1e-6 × max|ref|.

| Format | Quantized tensors | Checked | Worst relative difference | Gate |
| --- | --- | --- | --- | --- |
| FP8 native | 196 | 20 | 0.0e+00 | pass |
| FP8 CT channel | 196 | 20 | 0.0e+00 | pass |
| FP8 CT block | 196 | 20 | 0.0e+00 | pass |
| NVFP4 ModelOpt | 196 | 20 | 0.0e+00 | pass |
| NVFP4 CT | 196 | 20 | 0.0e+00 | pass |
| MXFP4 gpt-oss | 8 | 8 | 0.0e+00 | pass |

The first run differed by 0.29–0.34% on the three compressed-tensors formats: their decompression returns BF16 and
the readers returned float32. The readers now round as the library does; the gate was not changed.

Each 0.6B release checked against the BF16 master package (gate: `requantized`, 0 mismatched, min cosine ≥ 0.80,
no missing slots):

| Release | Verdict | Matched | Mismatched | Min cosine | Median cosine | Missing | Tied head absent | Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FP8 native | requantized | 86,803 / 86,803 | 0 | 0.9979 | 0.9996 | 0 | 0 | 43.2 s |
| FP8 CT channel | requantized | 86,803 / 86,803 | 0 | 0.998 | 0.9996 | 0 | 0 | 46.8 s |
| FP8 CT block | requantized | 86,802 / 86,802 | 0 | 0.9981 | 0.9996 | 0 | 1 | 30.4 s |
| NVFP4 ModelOpt | requantized | 86,802 / 86,802 | 0 | 0.9781 | 0.9956 | 0 | 1 | 26.5 s |
| NVFP4 CT | requantized | 86,803 / 86,803 | 0 | 0.9778 | 0.9956 | 0 | 0 | 49.0 s |

No slot was set aside as near-dead. Master mint: 44.1 s.

8B NVFP4 mint (`nvidia/Qwen3-8B-FP4`): 443,961 slots, peak memory 4.943 GB (gate ≤ 6 GB),
291.2 s. The first run was killed at 6.0 GB: a float64 copy of the 622M-value embedding row and a byte copy
per hashed row. Both are gone; fingerprints are unchanged (exact hashes identical, norms computed in pieces).

## Foreign neurons

25 FFN neurons (20 in layer 10, 5 in layer 20) replaced with neurons from SmolLM-135M, then INT4 (group 128).

- verify: 25/25 found, 0 false alarms (precision 100%, recall 100%), verdict `partially_foreign`
- diff against the master: `localized`, 90% of the change sits in 22 of 46502 slots

## Edits and tampering

| Case | Result |
| --- | --- |
| Rank-1 edit of layer 15 down_proj (2% relative norm, ROME-like) | diff `localized`: 100% of the change sits in layer 15 |
| One mantissa bit of one parameter flipped | verify `modified`, 1 slot not bit-exact, 0 sketch mismatches |
| Gaussian noise at 1e-4 of mean magnitude on every tensor (one training-like step) | verify `modified`, 35 of 46,502 slots still bit-exact |
| One byte flipped in ledger.parquet | package rejected: True |
| Licence field edited in manifest.json | package rejected: True |
| Package checked against a different trusted key | package rejected: True |

## Lineage

| Candidate vs SmolLM2-135M package | Verdict | Core slots matched | Median cosine |
| --- | --- | --- | --- |
| SmolLM2-135M-Instruct (fine-tune) | `modified` | 100% | 0.9968 |
| SmolLM-135M (independent training) | `unrelated` | 0% | 0.0023 |

diff SmolLM2-135M vs Instruct: `diffuse` (change spread over 100% of slots (training-like)),
total relative change 0.086.

## Merges

- Passthrough frankenmerge (layers 0-14 base, 15-29 Instruct), slot-level: lineage share {'HuggingFaceTB/SmolLM2-135M': 0.5, 'HuggingFaceTB/SmolLM2-135M-Instruct': 0.5}
- SLERP with t gradient [0, 0.5, 1] over 30 layers, layer-level ledger: share {'A': 0.5, 'B': 0.5}
- CycloneDX 1.6 strict JSON schema validation: {'smollm2.aibom': True, 'merge.aibom': True, 'slerp.aibom': True}

## Sketch study (K = 32 vs 64)

From `bench/sketch_study.py`, all non-tensor slots of SmolLM2-135M:

| Comparison | K=32 min / max cosine | K=64 min / max cosine |
| --- | --- | --- |
| INT4 g128 copy (same slot) | min 0.847 | min 0.848 |
| INT4 asymmetric g128 copy | min 0.932 | min 0.924 |
| FP8 copy | min 0.998 | min 0.999 |
| Different slot, same model | max 0.775 | max 0.765 |
| Same slot id, unrelated model | max 0.707 | max 0.496 |

K = 64 mainly tightens the unrelated-model tail. K = 32 already separates every case at a 0.80
threshold, so 0.2 keeps the 32-byte sketch. Revisit with 7B-scale outlier-heavy weights.

## OLMoE-1B-7B-0924 (7B MoE, 16 layers x 64 experts)

Slots: 1,050,179 (1,048,576 expert neurons, 1,024 router rows, 256 query heads,
256 KV groups, 67 tensors). Weights 13.84 GB BF16. Peak memory of the run 3.05 GB.

| Step | Result |
| --- | --- |
| Mint with sketch | 105.3 s, 40.24 MB ledger, 38.32 B/slot, 0.291% of weights |
| Mint without sketch | 51.4 s, 8.71 MB ledger, 8.29 B/slot, 0.063% of weights |
| Verify the master | `exact`, 85.2 s |

Re-quantized copies (streamed through `quantsim.LazyView`, nothing held in memory):

| Scheme | Verdict | Matched | Uncertain | Mismatched | Near-dead (not judged) | Time |
| --- | --- | --- | --- | --- | --- | --- |
| FP8 E4M3 | requantized | 1,050,175 | 0 | 0 | 4 | 205.4 s |
| INT4 g128 | requantized | 1,050,129 | 0 | 0 | 50 | 129.7 s |
| INT4 asymmetric g128 | requantized | 1,050,126 | 0 | 0 | 53 | 142.9 s |

Unauthorized expert swap (layer 15 expert 42 replaced by expert 7), served in INT4 g128: `partially_foreign`,
1,023 mismatched + 1 uncertain, all 1,024 flagged slots in L15/B42
(the expert has 1,024 neurons), no flags elsewhere.

### What OLMoE changed in the design

The first OLMoE run used the thresholds tuned on SmolLM2-135M and failed: INT4 g128 gave 11 mismatches and
39 uncertain slots, all genuine. Every one was a near-dead expert neuron in layer 0 (norm 16-200x below
its expert's median). INT4 shares scales across neighbouring neurons in down_proj and zeroed these
neurons' output columns; their true cosine fell to 0.6-0.7. The sketch was right; the decision rule was not.
Asymmetric INT4 does the opposite and lifts them (up to 8.4% of the median norm).

Rule in 0.2: a slot whose recorded norm is under 10% of its group median is reported as near-dead and not
judged, unless the candidate's norm reaches 25% of that median (a real neuron swapped in sits near 100%).
SmolLM2 results above are unchanged under this rule.

## Non-weight parts (SEC1, Qwen2.5-1.5B-Instruct)

Master `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa798`. Pre-registered gates (sha256 `3219828d…`), judged as fixed:

| Gate | Result |
|---|---|
| C-1 tampering found (M1 template line, M2 special-token id swap, M3 auto_map + code, M4 weights as pickle, M5 sampling) | **pass** 5/5: each case flags exactly its part and its warning, weights still `exact` |
| C-2 no false alarm on official re-uploads | **fail**: same revision and the later README-only revision clean; official AWQ / GPTQ-Int4 / GPTQ-Int8 differ in `generation_config` only by `transformers_version` (4.37.0 → 4.41.1); official GGUF differs in vocabulary (271 `[PADn]` padding tokens counted) and in the chat template |
| C-3 signature | **pass**: one byte in `components.json` or in the ledger breaks the signature |
| C-4 cost | **pass**: parts take 0.6% of minting (0.30 s of 48.1 s) and 0.6% of verifying (0.27 s of 47.5 s) |

Post hoc (after judging; gates unchanged): two definition errors were fixed — library provenance fields are left out
of config hashes, and GGUF unused padding tokens are left out of the vocabulary. With them the AWQ/GPTQ re-uploads are
clean, and the GGUF keeps one difference that is real: its chat template is the one of master revision `b9d14db3`
(before the tool-call JSON braces were fixed), not the current one.

Real-world record: 200 random Hub repos tagged `base_model: Qwen/Qwen2.5-1.5B-Instruct` (pool 4,786, seed 20261215;
2 unreadable: gated / HTTP error). Counting a part the repo does not ship as absent rather than changed:

| Flag | Repos (of 198) |
|---|---|
| SPECIAL_TOKENS_CHANGED | 170 (mostly an added `special_tokens_map.json` or role entries in `tokenizer_config`) |
| PICKLE_PRESENT | 104 (88 only trainer state: `training_args.bin`, `optimizer.pt`, `scheduler.pt`, `rng_state.pth`; 10 ship weights as pickle) |
| GENCFG_CHANGED | 15 (fields: bos/pad/eos ids, sampling) |
| TEMPLATE_CHANGED | 12 |
| REMOTE_CODE | 1 (evaluation scripts in the repo, no `auto_map`) |
| no flag | 19 |

The special-token flag is too broad for triage as defined: it fires when a repo merely restates the same tokens in
another file. A narrower rule (compare the effective id and role maps) is proposed for the next pre-registration.

## A real neuron map imported as skill cards (gmauto → AIBOM-N)

EleutherAI/pythia-14m @ `cf967c0a` (6 layers × 512 FFN neurons; local weights match the published LFS SHA-256),
mapped with the project's gmauto code (v0.4.1 path: character needles, peak knockout layers, k = 64), then minted and
imported. Map: 185 s, 1.22 GB peak; all three measurement gates pass (knockout prediction, needle-normalised, 0.78);
20 pools, 17 confirmed.

| Step | Result | Time |
| --- | --- | --- |
| mint | 3,136 slots (ffn 3,072, head 24, tensor 40) | 1.3 s |
| skills-import with `--model` | 20 cards (17 confirmed), all 3,072 annotated slots in the ledger, weights and origin hash match, `binding: weights` | 0.5 s |
| verify after import | `exact`, signature valid | — |
| import into a SmolLM2-135M package | refused: layer 6 has 0 map units, 1,536 package units (before 0.2.0.dev5 this was accepted) | — |
| map files edited / weights one bit off / right weights but another model's package | refused (map hash, weight hash, origin hash) | — |

## Real quantized releases (GGUF, GPTQ, AWQ)

Files published on Hugging Face by third parties, read with `aibom_n.formats` and checked against packages
minted from the original safetensors. Raw numbers: [bench/real_formats_results.json](../bench/real_formats_results.json).

| Release | Master package | Verdict | Bit-exact | Matched | Mismatched | Near-dead | Median cosine |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gguf f16 | SmolLM2-135M-Instruct | `requantized` | 44,418 | 46,502 | 0 | 0 | 1.0 |
| gguf Q8_0 | SmolLM2-135M-Instruct | `requantized` | 61 | 46,502 | 0 | 0 | 0.9999 |
| gguf Q6_K | SmolLM2-135M-Instruct | `requantized` | 61 | 46,502 | 0 | 0 | 0.9999 |
| gguf Q5_K_M | SmolLM2-135M-Instruct | `requantized` | 61 | 46,502 | 0 | 0 | 0.9994 |
| gguf Q4_K_M | SmolLM2-135M-Instruct | `requantized` | 61 | 46,502 | 0 | 0 | 0.9989 |
| gguf Q4_0 | SmolLM2-135M-Instruct | `requantized` | 61 | 46,502 | 0 | 0 | 0.9964 |
| gguf IQ4_XS | SmolLM2-135M-Instruct | `requantized` | 61 | 46,502 | 0 | 0 | 0.997 |
| gguf Q3_K_M | SmolLM2-135M-Instruct | `requantized` | 61 | 46,502 | 0 | 0 | 0.9971 |
| gguf Q2_K | SmolLM2-135M-Instruct | `requantized` | 61 | 46,502 | 0 | 0 | 0.9943 |
| gptq int4 g128 sym (AutoRound) | SmolLM2-135M-Instruct | `requantized` | 62 | 46,502 | 0 | 0 | 0.9942 |
| gptq int4 g128 asym (AutoRound) | SmolLM2-135M-Instruct | `requantized` | 62 | 46,502 | 0 | 0 | 0.9945 |
| gptq int2 g128 (AutoGPTQ) | SmolLM2-135M-Instruct | `partially_foreign` | 61 | 35,421 | 16 | 0 | 0.85 |
| awq int4 g64 sym | SmolLM2-135M-Instruct | `requantized` | 62 | 46,502 | 0 | 0 | 0.9949 |
| awq int4 g64 asym | SmolLM2-135M-Instruct | `requantized` | 62 | 46,502 | 0 | 0 | 0.9952 |
| base: gptq int4 g128 sym | SmolLM2-135M | `requantized` | 62 | 46,502 | 0 | 0 | 0.9942 |
| base: awq int4 g64 sym | SmolLM2-135M | `requantized` | 62 | 46,502 | 0 | 0 | 0.9949 |
| Instruct Q4_K_M vs BASE package | SmolLM2-135M | `requantized` | 0 | 46,502 | 0 | 0 | 0.9957 |
| Instruct Q4_K_M vs SmolLM-135M package | SmolLM-135M | `unrelated` | 0 | 16 | 46,359 | 1 | 0.0024 |

- GGUF: llama.cpp permutes q_proj/k_proj rows for RoPE; the reader undoes it (the f16 file reconstructs
  every tensor with cosine 1.0). Stacked MoE expert tensors are split per expert.
- GPTQ: AutoGPTQ v1 stores zero points minus one; reading them as v2 drops tensor cosine from 0.994 to 0.94.
- The 2-bit GPTQ release flags 16 slots: at 2 bits the slots are damaged (median cosine 0.85).
- An Instruct release checked against the base package reads `requantized`: sketches cannot see a
  fine-tune under quantization. A release package (`mint RELEASE --derived-from MASTER`) closes this:
  the signed Q4_K_M package verifies its own file as `exact` and a different quant (Q4_0) as `requantized`.

## Llama-2-7B (dense, 6.74B parameters, bf16, 2 shards)

NousResearch/Llama-2-7b-hf (13.48 GB) and TheBloke/Llama-2-7B-GGUF `llama-2-7b.Q4_K_M.gguf` (4.08 GB,
SHA-256 matches the published LFS object). 2 CPU cores, 7 GB RAM; each step in its own process.

| Step | Result | Time | Peak RSS |
| --- | --- | --- | --- |
| mint (with sketches) | 354,403 slots (ffn 352,256, head 1,024, kv 1,024, tensor 99), 39.0 B/slot, 0.103% of weights | 171 s | 2.73 GB |
| verify master | `exact`, 354,403 / 354,403 bit-exact | 151 s | 2.86 GB |
| verify Q4_K_M GGUF | `requantized`, 354,371 matched, 0 mismatched, cosine min 0.986 / median 0.998; 32 RoPE `inv_freq` buffers absent (derived, not counted) | 179 s | 5.91 GB |
| mint the GGUF as a release (`--derived-from`) | chained to the master: `requantized`, 0 mismatched, signature valid; one read of the model since 0.2.0.dev5 (408 s before) | 247 s | 5.74 GB |
| one bf16 bit flipped in layer 30 `down_proj` | `modified`, the one slot named: `ffn/L30/B-/U777` | 168 s | 2.84 GB |

The first GGUF run read `structure_changed`: llama.cpp drops the per-layer RoPE `inv_freq` buffers, which the
safetensors master carries. Derived buffers (`rotary_emb.inv_freq`, GPT-2 attention masks) are now reported as
`derived_buffers_absent` instead of missing slots.
