# aibom-n

Reference implementation of **AIBOM-N** (spec 0.2-draft), an AI bill of materials at the level of
neurons, attention heads and MoE experts.

Model-level AIBOMs (SPDX 3.0 AI profile, CycloneDX ML-BOM) record *which model* you have. AIBOM-N records
*which slot came from where*, proves the weights still match a signed record after re-quantization, and
points at the exact neurons that were swapped or edited.

SmolLM2-135M with 25 FFN neurons swapped in from SmolLM-135M, then served in INT4:

```
$ aibom-n verify served-int4/ smollm2.aibom --pubkey 7e58...
verdict   PARTIALLY_FOREIGN
package   signature valid; files ok
slots     46,502 compared, 61 bit-exact
          46,477 matched, 0 uncertain, 25 mismatched (sketch cos min -0.3308, median 0.991)
flagged:
  mismatch  ffn/L10/B-/U718          cos -0.331
  mismatch  ffn/L20/B-/U818          cos -0.320
  ...
mismatches by layer: L10: 20, L20: 5
```

## Install

From the release wheel (Python >= 3.10):

```
pip install https://github.com/RealBrother-AGILAB/aibom-n/releases/download/v0.2.0.dev30/aibom_n-0.2.0.dev30-py3-none-any.whl
```

From a clone of this repository:

```
pip install -e .            # Python >= 3.10
pip install -e .[test]      # + pytest, CycloneDX schema validator
```

Dependencies: numpy, scipy, ml_dtypes, pyarrow, blake3, cryptography, PyYAML, requests; `gguf` for GGUF files. No torch
needed. Readable formats: safetensors (BF16 / F16 / F32 / FP8, single or sharded), GPTQ (2-8 bit, AutoGPTQ
and AutoRound exports), AWQ (GEMM, 4 bit) and GGUF (all llama.cpp quant types, K- and I-quants included).

## Commands

| Command | What it does |
| --- | --- |
| `aibom-n keygen KEY [--passphrase]` | Create an Ed25519 publisher key (encrypted with a passphrase if asked) |
| `aibom-n resign PKG --out NEW --key KEY` | Copy a package and sign it with a new publisher key; the ledger is unchanged, the old signature and every file hash are checked first |
| `aibom-n rotation-cosign STMT --key OLD` / `rotation-verify STMT` | Countersign and check a key-rotation statement (old key and new key both sign the list of re-signed manifests) |
| `aibom-n mint MODEL --key KEY` | Fingerprint every slot and record the non-weight parts, write a signed `.aibom/` package |
| `aibom-n mint RELEASE --derived-from MASTER_PKG` | Sign a quantized release (GGUF/GPTQ/AWQ) and chain it to its master |
| `aibom-n mint hf:owner/repo@rev --out PKG --key KEY` / `aibom-n verify hf:owner/repo@rev PKG` | Issue or check a ledger straight from the Hugging Face Hub with HTTP range requests, without storing the model: every file once for its SHA-256, every tensor in name order for the origin hash, then the tensors again for the fingerprints (about 3x the model size in traffic). The ledger equals the one a local copy gives |
| `aibom-n plan MODEL` or `aibom-n plan hf:owner/repo@rev` | Slot layout (neurons, heads, KV groups, experts, router rows, tensors) and canonical-sketch scheme of a model; with `hf:` only the safetensors headers are read (no weights) |
| `aibom-n verify MODEL PKG` | Check a checkpoint in any precision against a package: `exact`, `requantized`, `modified`, `partially_foreign`, `unrelated` |
| `aibom-n verify MODEL PKG --permutation [--perm-out TABLE]` | First match re-ordered FFN neurons, query heads (inside their KV group), KV heads and MoE experts back to the recorded slots (exact fingerprint, then sketch with maximum-weight assignment); a function-preserving shuffle is then judged `exact_permuted` / `requantized_permuted` instead of `unrelated`. Sketch-stage groups get a p-value against a null measured between independently trained models |
| `aibom-n requant-check RELEASE --master DIR --recipe R --llama-cpp DIR` (or `--ledger PKG`) | Rebuild the release from the master with the signed quantization recipe and compare tensor data block by block: `reproduced` or `deviated` with the differing neurons and heads (catches rounding-direction edits that stay within one quantization step) |
| `aibom-n diff A B` | Slot-level change map between two checkpoints; flags localized edits |
| `aibom-n from-mergekit CFG --out PKG` | Lineage from a mergekit YAML (slot-level if `--model` is given) |
| `aibom-n export PKG -o bom.json [--spec-version 1.7] [--base-url URL]` | CycloneDX 1.6 or 1.7 JSON with pedigree and `aibom-n:` properties (names defined in `docs/taxonomy/aibom-n.md`; registration of the namespace in the CycloneDX property taxonomy is proposed in [CycloneDX/cyclonedx-property-taxonomy#233](https://github.com/CycloneDX/cyclonedx-property-taxonomy/pull/233)). Also manufacturer, version, purl, model card (architecture, parameter count) and `externalReferences` to the ledger files and transparency proof |
| `aibom-n export PKG --format spdx3 -o pkg.spdx.json` | SPDX 3.0.1 JSON-LD: the model as an `ai_AIPackage`, ancestors / master via `descendantOf`, ledger files via `hasEvidence`, `aibom-n:` properties as a `CdxPropertiesExtension`. Passes the official SPDX 3.0.1 JSON schema and SHACL model (`spdx3-validate`) |
| `aibom-n oms-check MODEL.sig PKG [--model DIR --oms-key KEY.pub]` | Match an OpenSSF model signature (`model-signing`, sigstore bundle) to the ledger file by file; the signature itself is verified by the `model-signing` library (optional dependency). Names every file that differs from the signed digest or the ledger record |
| `aibom-n audit PKG [--model M]` | Tier 1 (package + bit-exact), Tier 2 (serving), Tier 3 (lineage, licences) |
| `aibom-n inspect PKG --slot URI` | One slot's record |
| `aibom-n components A B [--only KINDS] [--strict]` | Compare non-weight parts (tokenizer, special tokens, chat template, configs, code, pickle) of two model dirs, GGUF files or packages, with warning flags |
| `aibom-n skills-import MAP_DIR PKG --key KEY [--model M]` | Add signed skill cards from a neuron-map export (gmauto `aibom-n/` folder); every member slot must be in the ledger and every measured layer must match the package unit for unit; `--model` also ties the map to the package's weights |
| `aibom-n skills PKG` | List a package's skill cards |
| `aibom-n verify-keyed MODEL PKG --keyed-dir DIR` | Check a checkpoint against the issuer's keyed sketches (seeds and keyed values handed over by the issuer, checked against the signed commitment); catches slots changed inside the public projection's null space |
| `aibom-n log-append PKG --log DIR --log-key KEY` | Enter a signed package in an append-only Merkle log (RFC 6962) and add `transparency.json` with its inclusion proof |
| `aibom-n log-verify PKG --log-pubkey HEX [--log DIR] [--rotation STMT]` | Check the inclusion proof against a trusted log key; with the log, also consistency and every issuer recorded for the same origin; a change of issuer is accepted as explained when a key-rotation statement signed by both keys covers it |
| `aibom-n log-lookup ORIGIN --log DIR` | List logged issuances of one origin hash |
| `aibom-n rekor-verify PKG` / `--log-index N` | Verify a package's Rekor entry (or any public entry) offline: inclusion, checkpoint and SET signatures |
| `aibom-n rekor-submit PKG --key KEY --yes` | Enter the package in a public Rekor log as a DSSE entry over its manifest (the log keeps hashes, signature and key; permanent; refused without --yes) |
| `aibom-n invariant A [B] [--out FP.json]` | Rotation- and permutation-invariant fingerprint (singular values after folding norm weights); with B, distance and verdict (threshold 0.0018); `--v2` also ignores neuron and head rescaling (threshold 0.0031) |

## Package layout

```
model_repo/.aibom/
├── manifest.json        # model, origins, sketch params, SHA-256 of every other file, Ed25519 signature
├── ledger.parquet       # one row per slot
├── components.json      # non-weight parts: tokenizer, special tokens, chat template, configs, code, pickle (hashed)
├── transparency.json    # log inclusion proof (outside the signature; the logged leaf commits to manifest.json)
├── assembly.lock.json   # merge lineage
├── skills/<id>.skill.json  # skill cards: a function and the slot_uids that carry it
├── annotations/gm_*      # per-slot neuron-map table, pools, map metadata (from skills-import)
```

Ledger columns: `slot_uid` (uint64), `status_flag` (bitmask), `origin_ref`, `origin_slot_uid`,
`weight_fp_b3` (64-bit BLAKE3 of the master fp32 vector), `sketch` (32 x int8), `norm_f16`, and
profile-specific columns.

## What a slot is

| unit_type | Slot | Vector fingerprinted |
| --- | --- | --- |
| 0x1 ffn | FFN neuron i (dense or expert e) | gate row i, up row i (+ biases), down column i |
| 0x2 router | MoE router row e | router row e |
| 0x3 head | Query head h | q rows of h (+ bias), o_proj columns of h |
| 0x5 kv | KV head group g | k rows and v rows of g (+ biases) |
| 0x6 tensor | Any tensor not claimed above | whole tensor (embeddings, norms, unknown archs) |
| 0x7 layer | Whole layer | none (merge lineage without weights) |

Quantized releases are read through dequantizing readers: GPTQ, AWQ, GGUF, and (from dev9, `aibom_n/readers/`)
FP8 block / channel (native and compressed-tensors), NVFP4 (ModelOpt and compressed-tensors) and MXFP4 (gpt-oss).
Other tools can use the readers directly: `from aibom_n.readers import open_quantized`.

Every parameter belongs to exactly one slot (tested). Supported layouts: Llama family (Llama, Mistral,
Qwen2, Qwen3, SmolLM, Granite, OLMo2, Gemma, Qwen3.5 / Qwen3-Next with gated query heads under any `<prefix>.layers.N`),
per-expert MoE (OLMoE, Qwen2-MoE style with its shared expert, Mixtral, gpt-oss fused experts), merged projections
(GraniteMoE `input_linear`/`output_linear`, Phi-3 `qkv_proj`/`gate_up_proj`, split by a view into the same slots
as the unmerged layout), GPT-NeoX (Pythia). The canonical sketch uses 1+gamma for zero-centred norms (Gemma,
Qwen3-Next, Qwen3.5), the pre-feedforward norm for Gemma 2/3, and is switched off (and recorded so) for post-norm
models such as OLMo-2. Anything else
falls back to tensor-level slots.

## Measured results (real checkpoints)

OLMoE-1B-7B (7B MoE, 1,050,179 slots), 2 CPU cores, no GPU:

| Check | Result |
| --- | --- |
| Mint, with / without sketch | 105.3 s, 40.24 MB (0.291%) / 51.4 s, 8.71 MB (0.063%) |
| FP8, INT4 g128, INT4 asymmetric copies | all `requantized`, 0 mismatched |
| Expert 42 of layer 15 swapped, served INT4 | all 1,024 of its neurons flagged, nothing else |

Third-party quantized releases of SmolLM2-135M-Instruct downloaded from Hugging Face (bartowski GGUF,
AutoRound GPTQ/AWQ, AutoGPTQ 2-bit), checked against a package minted from the original safetensors:

| Release | Verdict | Mismatched slots | Median sketch cosine |
| --- | --- | --- | --- |
| gguf f16 | `requantized` | 0 | 1.0 |
| gguf Q8_0 | `requantized` | 0 | 0.9999 |
| gguf Q6_K | `requantized` | 0 | 0.9999 |
| gguf Q5_K_M | `requantized` | 0 | 0.9994 |
| gguf Q4_K_M | `requantized` | 0 | 0.9989 |
| gguf Q4_0 | `requantized` | 0 | 0.9964 |
| gguf IQ4_XS | `requantized` | 0 | 0.997 |
| gguf Q3_K_M | `requantized` | 0 | 0.9971 |
| gguf Q2_K | `requantized` | 0 | 0.9943 |
| gptq int4 g128 sym (AutoRound) | `requantized` | 0 | 0.9942 |
| gptq int4 g128 asym (AutoRound) | `requantized` | 0 | 0.9945 |
| gptq int2 g128 (AutoGPTQ) | `partially_foreign` | 16 | 0.85 |
| awq int4 g64 sym | `requantized` | 0 | 0.9949 |
| awq int4 g64 asym | `requantized` | 0 | 0.9952 |

The same Q4_K_M file checked against an unrelated model's package (SmolLM-135M): `unrelated`.

The table was measured with 0.2.0.dev23. The twelve GGUF Q8_0 to Q2_K, GPTQ int4 and AWQ releases were checked again
with the dev30 rule (siblings comparison): the same verdicts, 0 mismatched, at most 8 slots uncertain. The same twelve
releases with the output weights of 50 FFN neurons set to zero: all 50 named, verdict `partially_foreign`.

SmolLM2-135M (BF16, 46,502 slots) as the signed master. Details and reproduction in
[docs/BENCHMARK.md](docs/BENCHMARK.md).

| Check | Result |
| --- | --- |
| Mint / verify time, 135M model, 2 CPU cores | 5.2 s / 5.1 s |
| Ledger size | 8.6 B/slot without sketch, 38.8 B/slot with sketch |
| FP8, INT4 (g32, g128, asymmetric) copies | all `requantized`, 0 of 46,502 slots mismatched |
| 25 foreign neurons from SmolLM-135M, then INT4 | 25 of 25 found, 0 false alarms |
| One mantissa bit flipped in one parameter | `modified`, the one slot named |
| Rank-1 edit (ROME-like) in layer 15 | `localized`, 100% of change in layer 15 |
| SmolLM2-135M-Instruct (fine-tune of the master) | `modified`, every slot still matched |
| SmolLM-135M (independently trained) | `unrelated` |
| Ledger byte flip / manifest edit / wrong key | all rejected |
| CycloneDX 1.6 export | passes the official JSON schema |

## Limits of this version

- Below 3 bits the slots themselves are damaged: a 2-bit GPTQ release gives median cosine 0.85 and flags
  16 slots. Verifying 2-bit releases against a master is out of range; sign the release itself instead.
- A slot of a quantized copy is compared with the fixed rule and with its siblings (same unit type, layer and block;
  dev30). Not detected: small edits, an output scaled by less than about a third, 3-bit and coarser copies, and a
  change made to half a layer at once. `uncertain` slots cannot be settled from the ledger; compare them with the
  base weights.
- Near-dead slots (norm under 10% of their group median) are not judged after lossy quantization
  unless their norm grows to a real neuron's size; see docs/BENCHMARK.md for why.
- A sketch cannot tell a light fine-tune from a re-quantization: an Instruct GGUF checked against the base
  package reads `requantized`. Bit-level proof needs either the master precision or a package minted from
  the release itself (`mint --derived-from`), which every quantized release should carry.
- Permuting neurons defeats slot matching; use `invariant` to recognise rotated or permuted copies. The invariant
  fingerprint sees the same weights, not lineage: a fine-tune reads as different. Version 1 does not cover neuron or
  head rescaling; version 2 (`--v2`) does.
- The public sketch can be evaded by an attacker who knows its projection (changes inside its null space). The keyed
  sketch closes that gap for the issuer and for auditors it hands the seeds to; handing them over ends keyed
  protection for that model.
- The AIBOM-N transparency log (`log-append`) is a local directory kept by its operator, not a hosted service. Entering
  a package in a public Rekor log is a separate, optional step (`rekor-submit`); `mint` and `log-append` do not do it.
- Without `--model`, a skill card is tied to the package by per-layer unit counts only (`binding: layer_counts`): a same-shape
  fine-tune of the mapped model would pass. Pass `--model` to tie cards to the exact weights.
- SSM channels (0x4): reserved; Mamba-style models still get tensor-level slots.
- Models the planner does not recognise get tensor-level slots only; `verify` then takes the match share over
  those (`match_share_basis`).

## Spec

Changes from v0.1 are listed in [docs/SPEC-0.2-CHANGES.md](docs/SPEC-0.2-CHANGES.md).
How to record the result of a weight check (a quantized release against its master) with existing CycloneDX
fields is described in [docs/cyclonedx-weight-check.md](docs/cyclonedx-weight-check.md).

## License

Apache-2.0. See `LICENSE`. Copyright 2026 RealBrother Inc. (주식회사 리얼브라더) / AGI Lab.
