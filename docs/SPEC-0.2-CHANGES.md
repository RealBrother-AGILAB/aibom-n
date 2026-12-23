# AIBOM-N 0.2-draft: changes from v0.1

The changes below are implemented and covered by tests.

| # | v0.1 issue | 0.2 decision | Where |
| --- | --- | --- | --- |
| 1 | `origin_hash` said 16 bytes but the URI example used 8 | 16 bytes = 32 hex chars in URIs; the manifest stores the full SHA-256. Shorter hashes are rejected | `slots.make_uri`, `tensors.origin_hash` |
| 2 | Tier 1 listed fp32 metadata, but the seal is destroyed by fp32 | Tier 1 bit-exact checks need master precision; seal values live in float64 in the ledger | `ops.verify`, `ledger.SCHEMA` |
| 3 | `weight_fp_b3` (a hash) cannot support a cosine check after quantization | Two fingerprints: `weight_fp_b3` for bit identity, plus a 32-byte int8 random-projection `sketch` and `norm_f16` for Tier 2 | `fingerprint.py` |
| 4 | Generic models have no trained alpha, so a metadata seal does not detect retraining | Generic profile: Tier 1 = signed exact fingerprints per slot (detects one flipped bit) | `ops.mint`, `ops.verify` |

Added in 0.2.0.dev4:

- **Skill cards** (`skills/<id>.skill.json`, spec "aibom-n skill card 0.2"): `skill_id`, `function`, `layer`,
  `status` (confirmed / candidate), `evidence`, `model` {name, origin_hash}, `source` (map tool, map metadata hash,
  whether the weights were checked), `units_ref` {count, slot_uids, uris}. Cards and the per-slot map are pinned by the
  package signature. Import refuses a map whose own file hashes do not match its metadata, any member slot missing from
  the ledger, and (with `--model`) weights that differ from the ones the map was measured on.
- **Streaming writes**: transplant and revoke copy the checkpoint files and overwrite only the byte ranges of tensors
  that change (shapes and dtypes are unchanged, so headers and offsets stay valid). Memory is bounded by the touched slot
  groups; a restore gives byte-identical shard files.

Changed in 0.2.0.dev30 (SEC3, `verify` on copies of another precision; packages and issued values are unchanged):

- Until dev23 a slot of a quantized copy matched when the plain or the canonical sketch met one fixed rule (cosine 0.80,
  norm within 15%). A neuron whose output weights were zeroed before quantization often met it: under Q8_0 1% to 69% of
  such neurons passed, depending on model and layer. dev30 also compares each slot with its siblings (same unit type,
  layer and block); see `aibom_n/siblings.py` for the limits.
- New state `altered` (counted in `mismatched_slots`, listed in `flagged`, total in `altered_slots`): part of the slot is
  off while its siblings are fine. `uncertain` now also covers slots the ledger alone cannot settle. `siblings` in the
  result says which sketch was used, how many slots were judged, and how many were quantized too coarsely for the test.
- A copy that was called `requantized` can therefore be called `partially_foreign` now. Existing packages need no
  re-issue or new signature; the comparison uses columns they already have.
- Checked on twelve public copies of SmolLM2-135M-Instruct (GGUF, GPTQ, AWQ): all `requantized`, none altered, at most 8 of
  46,502 slots uncertain. With 50 neurons switched off, the old rule kept the verdict `requantized`; dev30 names all 50.
- Not detected: small edits, an output scaled by less than about a third, 3-bit and coarser copies, and a change made to
  half a layer at once.

Added in 0.2.0.dev23 (portability; no change to the package format, hashes or verdicts):

- Text files are read and written as UTF-8 with LF line ends on every platform, so `skills`, `skills-import` and `export`
  work on Windows with a non-UTF-8 code page. Characters the console cannot show are escaped instead of raising an error.
- `scipy` (used by `verify --permutation`) and `requests` (used by the Rekor commands) are declared dependencies.
- `.gitattributes` keeps LF in checkouts: a CRLF conversion changed the bytes of the signed test manifest.
- `merges.txt` with CRLF line ends is compared with the merges in `tokenizer.json` like its LF form.

Added in 0.2.0.dev12 (RKR1 R-3):

- `rekor-submit` enters a package as a `dsse` entry by default: a DSSE envelope (payloadType
  `application/vnd.aibom-n.manifest+json`, payload = manifest.json) signed with the issuer's Ed25519 key. The log keeps
  the payload and envelope hashes, the signature and the public key, not the manifest. `rekor-verify PKG` checks that
  the logged payload hash is this manifest's SHA-256, that the logged signature verifies over it, and that the logged
  key is the package's issuer key. `--kind rekord` remains (Rekor staging no longer accepts it).

Added in 0.2.0.dev11 (SEC1b, GOSS1, SCL1, RKR1):

- **Special-token warning by meaning (SEC1b).** Each special-token record carries `summary.semantics`: added tokens
  {id: [content, special]} (tokenizer.json added_tokens, then tokenizer_config added_tokens_decoder; GGUF control = special,
  user-defined = not), roles eos/bos/unk/sep/cls/mask/pad (tokenizer_config, else special_tokens_map; GGUF *_token_id),
  add_bos. `diff` (rule "v2", default) warns SPECIAL_TOKENS_CHANGED only for (a) an id whose content or special flag
  changed or that disappeared, (b) a new token other than a padding-only one, (c) a changed eos/unk/sep/cls/mask, (d) a
  changed bos that is actually prepended, or a bos newly prepended. Pad changes and representation differences
  (special_tokens_map.json present or not, decoder omitted) are `notes`. Without semantics on one side (older packages,
  or no tokenizer files) the v1 rule applies. Hashes and the signature scope are unchanged; results carry `special_rule`.
- **gpt-oss experts (GOSS1).** Fused `mlp.experts.gate_up_proj` [E,H,2I] (gate/up interleaved), `down_proj` [E,I,H] and
  their biases are read as per-expert `mlp.experts.e.{gate,up,down}_proj.{weight,bias}` (BF16 and MXFP4 alike), so each
  expert neuron is an FFN slot (block = expert). `mlp.router.weight` (+bias) is a router slot; `self_attn.sinks` joins
  the head slots.
- **Invariant fingerprint version 2 (SCL1).** Also invariant to SwiGLU neuron rescaling (up × c, down ÷ c), per-KV-group
  q/k rescaling and per-KV-group v/o change of basis: per layer the singular values of the stacked W_q,hᵀW_k,g(h) and
  W_o,hW_v,g(h) blocks, of W_down(W_up·γ), and of W_gate·γ, plus the embeddings. Threshold 0.0031 (calibration:
  rescaled/rotated/permuted SmolLM2 copies ≤ 9.8e-5, Pythia 70m/14m seed pairs ≥ 0.099). `invariant --v2`.
- **Rekor bridge (RKR1).** `rekor-verify` checks a Rekor entry offline: leaf hash in the uuid, RFC 6962 inclusion,
  checkpoint (C2SP signed note) signed by the log key and naming the proof's size and root, and the signed entry
  timestamp. `rekor-submit --yes` enters manifest.json as a `rekord` entry signed with the issuer key and keeps the
  response in `rekor.json` (outside the signature); `rekor-verify PKG` also checks that the entry is for this manifest
  and issuer key.

Added in 0.2.0.dev10 (SEC2, adversarial robustness):

- **Keyed sketch** (manifest field `keyed_sketch`): a second int8 sketch per slot from a secret projection.
  Seed per unit type = HMAC-SHA256(issuer secret, "aibom-n keyed sketch 1" ∥ origin_hash ∥ unit_type byte); the
  Rademacher generator takes all 256 bits. The keyed values are not in the ledger: with open weights an attacker
  holding published keyed sketches recovers the projection by least squares once there are about twice as many slots as
  dimensions (measured on SmolLM2-135M FFN slots: 100% of signs). The issuer keeps `keyed.npy`, `keyed_uids.npy`,
  `keyed.json` and `seeds.json` in its own directory; the signed manifest holds `sketch_sha256`, `uids_sha256` and
  `seed_commits` {unit_type: SHA-256("aibom-n keyed seed commit 1" ∥ seed)}. `verify-keyed` (public build) checks
  those commitments, then flags slots whose keyed cosine is below 0.80 or whose norm moved (same rule and near-dead
  exclusion as `verify`). Issuing (the secret, the HMAC) exists only in the issuer's build.
- **Transparency log** (`transparency.json`, not covered by the signature): RFC 6962 Merkle tree (leaf 0x00, node
  0x01) over canonical JSON leaves {manifest_sha256, issuer_pubkey, origin_hash, model, time}; tree heads
  {size, root, time, log_pubkey} signed with the log operator's Ed25519 key. The proof holds the leaf, index, audit
  path and signed tree head. `log-verify` recomputes the leaf from the package, checks the path and the tree-head key;
  with the log directory it also checks consistency (RFC 6962 consistency proof) and lists every issuer of the same
  origin, earliest first. `manifest.files` and the unpinned-file check skip `transparency.json`.
- **Invariant fingerprint** (`aibom_n/invariant.py`, format "aibom-n invariant fingerprint 1"): per matrix, singular
  values after folding each RMSNorm/LayerNorm weight into the matrices that read its output (Llama family, GPT-NeoX).
  Distance = median over shared matrices of ‖s_A − s_B‖ / ‖s_A‖; same weights if ≤ 0.0018 (pre-registered from a
  calibration set: rotated/permuted SmolLM2-135M copies ≤ 6.7e-5, independently trained Pythia-70m/14m ≥ 0.048).

Added in 0.2.0.dev9 (PREC1, new precision formats):

- **Readers** (`aibom_n/readers/`, shared with other tools such as a neuron-map exporter): FP8 block (native,
  `weight_scale_inv`), FP8 compressed-tensors (channel / block / tensor `weight_scale`), NVFP4 ModelOpt (`weight`
  uint8 + e4m3 `weight_scale` per 16 + `weight_scale_2`), NVFP4 compressed-tensors (`weight_packed`, `weight_scale`,
  `weight_global_scale`), MXFP4 gpt-oss (`*_blocks`, E8M0 `*_scales` per 32, exposed as `[E, in, out]`). Each reader
  shows the master's tensor names and shapes with dequantized values; scale, global-scale, activation-scale and KV-scale
  tensors are hidden and listed as derived. `open_model` routes these formats before the GPTQ/AWQ path (before dev9 an
  FP8 or FP4 release with a `quantization_config` was read as GPTQ/AWQ and its scales appeared as extra tensors).
- Values follow each format's reference library bit for bit: compressed-tensors decompression returns BF16 (the scale
  dtype for FP8, the unpack default for NVFP4), so the CT readers round to BF16; the native FP8, ModelOpt NVFP4 and
  MXFP4 readers return exact float32. e2m1 nibble order: low nibble = even element.
- Stored dtypes are reported as `FP8_E4M3_BLOCK128x128`, `FP8_E4M3_CHANNEL`, `FP8_E4M3_BLOCK`, `FP8_E4M3_TENSOR`,
  `NVFP4`, `MXFP4`; a release in these formats reads `requantized` against its BF16 master.
- **Tied output head**: with `tie_word_embeddings: true` a release that stores the embedding once (no `lm_head.weight`)
  is not missing a slot; `verify` reports it as `tied_head_absent`.
- Memory: exact fingerprints hash rows without copying them, and rows longer than 2^24 values (whole-tensor slots such
  as an 8B embedding) get their norm in pieces. An 8B NVFP4 mint now peaks at 4.9 GB (it was killed at 6 GB before).

Added in 0.2.0.dev8 (SEC1, non-weight parts):

- **Component slots** (unit type 0x8 `component`; layer 0xFFF; block = kind; unit_idx = index within the kind).
  Kinds: 1 tokenizer_vocab (model vocabulary only), 2 tokenizer_merges, 3 special_tokens (added tokens, the
  tokenizer_config decoder and role tokens, special_tokens_map), 4 chat_template (whitespace-normalised hash, raw
  SHA-256 kept), 5 tokenizer_config (remaining keys), 6 config, 7 generation_config, 8 remote_code (each `*.py`),
  9 pickle (each `*.bin/.pt/.pth/.pkl/.ckpt/...`), 10 executable (`*.so/.sh/.ipynb/...`). The ledger row's fingerprint is
  the first 8 bytes of the canonical SHA-256; `components.json` holds the record and is pinned by the signature.
  Pickle and code files are hashed as bytes only: never unpickled, imported or run.
- Config hashes leave out fields written by the saving library (`transformers_version`, `_from_model_config`,
  `_name_or_path`, `_commit_hash`). GGUF metadata is read without tensor data; its vocabulary leaves out control,
  user-defined and unused (padding) tokens, matching the HF split.
- `verify` reports `components` (same / changed / added / removed and warnings) next to the weight verdict;
  `diff` adds the same section; `components A B` compares a model directory, GGUF file or package with another.
- Warning flags: TEMPLATE_CHANGED, SPECIAL_TOKENS_CHANGED, GENCFG_CHANGED, REMOTE_CODE (new or changed code, or
  auto_map), PICKLE_PRESENT, EXECUTABLE_PRESENT. CycloneDX export lists every component with its SHA-256.

Added in 0.2.0.dev7:

Added in 0.2.0.dev6:

- **Non-finite stored constants** (Pythia keeps `attention.masked_bias = -inf`) are sketched as 0, so the sketch is
  defined and the same on every platform; the exact fingerprint still covers their bits.
- **GPT-NeoX mask buffers** (`attention.bias`, `attention.masked_bias`) count as derived buffers, like RoPE tables.
- **Tensor-level slots are matched by name** in `verify`: they are numbered by position in their layer, so a dropped
  buffer used to renumber the rest and read as missing slots.
- **Precision is judged on the weights proper** (`dtypes_core`, derived buffers left out): a float32 mask constant next
  to fp16 weights no longer makes a converted copy read `requantized`.

Added in 0.2.0.dev5 (first import of a real gmauto map):

- **Map-to-model binding.** Slot addresses alone do not tie a map to a model: a map of Pythia-14m (6 layers × 512 FFN
  neurons) imported without complaint into a SmolLM2-135M package, because every one of its addresses also exists there.
  Import now requires that each (unit type, layer) the map measured matches the package's unit count for that layer, and
  with `--model` that the model directory's origin hash equals the package's. Cards record the strength of the tie in
  `source.binding`: `weights` (same files and same origin hash), `layer_counts`, or `addresses`.
- **Release mint in one pass.** `mint --derived-from` reuses the fingerprints it has just taken for the check against
  the master instead of reading the model a second time (same verdict; Llama-2-7B Q4_K_M 408 s → 247 s).

Verdict rules added in 0.2.0.dev3: exact fingerprints are taken on fp32 values, so `exact` also requires the widest
stored float type to be unchanged (a float64 tensor cut to float32 reads `requantized`). For architectures the planner
does not recognise, the match share is taken over tensor-level slots (`match_share_basis`).
| 7 | `status_flag` values could be read as enum or bitmask | Bitmask: ACTIVE 0x01, TRANSPLANTED 0x02, REVOKED 0x04 | `slots.Status` |
| 9 | Only `manifest.json` was signed | The manifest pins the SHA-256 of every file in `.aibom/`; unpinned files fail verification | `manifest.verify_package` |

## Additions

- `unit_type 0x6 TENSOR`: any tensor not claimed by a slot, so the ledger always covers 100% of parameters.
- `unit_type 0x7 LAYER`: layer-level lineage when only a merge config is available.
- KV head groups use `unit_type 0x5` (k and v rows of one group).
- MoE router rows: `block_id` = expert id, `unit_idx` = 0, so a router row travels with its expert.
- Dense slots use `block_id = 0xFFFF`. The v0.1 skill-card uid `1152921504606846976` (= 1 << 60) is
  expert 0, neuron 0 of layer 0, which only exists in MoE models.

## Sketch parameters (measured, see BENCHMARK.md)

- K = 32 Rademacher projections, int8 at 1/32 sigma, seed `0xA1B04E00`, chunked by 65,536 input dims.
- Match: cosine >= 0.80 and |log norm ratio| <= 0.15. Uncertain: 0.50 to 0.80.
- Near-dead slots: recorded norm < 10% of the median of its (unit_type, layer, block) group. After lossy
  quantization these are reported, not judged, unless the candidate norm reaches 25% of that median.
- On SmolLM2-135M the lowest requantized-copy cosine was 0.847 (INT4, group 128). The highest
  cosine between different slots or unrelated models was 0.775.
