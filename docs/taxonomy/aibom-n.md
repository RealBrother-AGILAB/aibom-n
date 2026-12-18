# `aibom-n` Namespace Taxonomy

| Namespace | Description | Administered By | Taxonomy |
| --- | --- | --- | --- |
| `aibom-n` | Slot-level (per-neuron) AI bill of materials: properties that link a CycloneDX `machine-learning-model` component to a signed AIBOM-N ledger | RealBrother Inc. / AGI Lab | this document |

AIBOM-N records a fingerprint for every functional unit of a model: each FFN neuron, attention head, KV head group,
MoE router row, and (where no finer split is defined) whole tensor. It also records the non-weight parts that change
model behaviour, such as the tokenizer, chat template, configuration and code. These fingerprints are kept in a signed
ledger (a Parquet file plus a signed manifest), not in the BOM.

The properties in this namespace do not copy that data into CycloneDX. They do three things:

- point a BOM to the ledger by its hash and its signing key;
- summarise what the ledger covers;
- for a derived release (quantized, converted), record the verdict of its check against the master ledger.

A consumer verifies the claims by running the reference implementation on the ledger and the model. The BOM only
carries the pointer and the summary.

Specification: AIBOM-N 0.2 draft (`aibom-n/0.2-draft`). Reference implementation: `aibom-n` (Apache-2.0).

All values are strings, as required by CycloneDX. Numbers are base-10 integers or decimals. Booleans are `true` or `false`. Hashes are lowercase hex.

## Where the properties appear

- On the model component, which is `metadata.component` with `type: machine-learning-model`: every property in the
  tables "Model component" to "Transparency log".
- On the model card, `metadata.component.modelCard.properties[]`: the properties under "Model card".
- On each ancestor model in `metadata.component.pedigree.ancestors[]`: the properties under "Ancestors".
- On each non-weight part in `metadata.component.components[]` (`type: data` or `file`): the properties under "Parts".

## Model component

| Property | Description |
| --- | --- |
| `aibom-n:spec` | Version of the AIBOM-N specification the ledger follows, for example `aibom-n/0.2-draft`. |
| `aibom-n:ledger_sha256` | SHA-256 of the ledger file (`ledger.parquet`) this BOM refers to. |
| `aibom-n:ledger_level` | Granularity of the ledger: `slot` (one row per neuron, head, KV group, router row, tensor or part) or `layer` (one row per layer block; used for merges recorded without reading weights). |
| `aibom-n:slots` | Number of rows in the ledger. |
| `aibom-n:revoked_slots` | Number of rows the publisher has marked revoked (for example a neuron withdrawn after a finding). |
| `aibom-n:transplanted_slots` | Number of rows the publisher has marked as taken from another model. |
| `aibom-n:publisher_pubkey_ed25519` | Ed25519 public key (64 hex characters) that signed the ledger manifest. |
| `aibom-n:manufacturer_source` | Where the component's `manufacturer` comes from. Currently always `repository-owner`: the owner part of a model name of the form `owner/repository@revision`, as on Hugging Face. |
| `aibom-n:model:released` | Release date or date-time (ISO 8601) of the model, as given by the ledger publisher when the ledger was issued. Absent when not given. |

The model component also carries, without a property:

- `manufacturer`, `version` and, for a plain Hugging Face revision, `purl` (`pkg:huggingface/owner/repository@revision`),
  read from the model name;
- `externalReferences` to the ledger files with their SHA-256: `manifest.json`, `ledger.parquet` and
  `components.json` as `evidence`, `transparency.json` as `log`. The URLs are relative to the BOM unless the
  exporter is given the address where the package is published;
- `modelCard.modelParameters.architectureFamily` and `modelArchitecture` from the model configuration.

## Slot counts

These properties break `aibom-n:slots` down by kind of unit. Only kinds present in the ledger appear.

| Property | Description |
| --- | --- |
| `aibom-n:slots:total` | Number of rows, the same value as `aibom-n:slots`. |
| `aibom-n:slots:ffn` | FFN neurons, dense or MoE expert. One row per neuron: row *i* of the gate and up projections and column *i* of the down projection. |
| `aibom-n:slots:head` | Query attention heads. One row per head: its query rows and output-projection columns. |
| `aibom-n:slots:kv` | Key/value head groups: the key and value rows of one KV head. |
| `aibom-n:slots:router` | MoE router rows, one per expert. |
| `aibom-n:slots:ssm` | State-space or recurrent state channels. Reserved, not emitted by the current reference implementation. |
| `aibom-n:slots:tensor` | Whole tensors that are not split further: norms, embeddings, the output head, or every tensor of an architecture without a slot map. |
| `aibom-n:slots:layer` | Whole layer blocks (only in `layer`-level ledgers). |
| `aibom-n:slots:component` | Non-weight parts (see "Parts"). |

## Model card

| Property | Description |
| --- | --- |
| `aibom-n:n_params` | Number of parameters counted from the checkpoint's tensor shapes (quantized tensors count their unpacked size). |
| `aibom-n:dtypes` | Comma-separated storage types of the checkpoint's tensors, for example `BF16` or `GPTQ_INT4,F16`. |

## Transparency log

Present when the package holds an inclusion proof (`transparency.json`) from an AIBOM-N transparency log, an RFC 6962
Merkle tree of issued manifests.

| Property | Description |
| --- | --- |
| `aibom-n:transparency:logged_at` | Time the manifest was entered in the log (ISO 8601, UTC). |
| `aibom-n:transparency:index` | Position of the entry in the log, counted from 0. |
| `aibom-n:transparency:tree_size` | Size of the log when the inclusion proof was made. |
| `aibom-n:transparency:root_sha256` | Merkle root of the log at that size. |
| `aibom-n:transparency:log_pubkey_ed25519` | Ed25519 key of the log operator that signed the tree head. |

## Comparison method

| Property | Description |
| --- | --- |
| `aibom-n:sketch:alg` | Similarity sketch stored per slot, used to compare releases that are not bit-identical. Currently `rademacher-int8`: a 32-value random projection. |
| `aibom-n:sketch:canonical_version` | Present when the ledger also stores a canonical sketch, which stays the same when per-channel scales are folded into normalisation weights (for example by AWQ or llama.cpp conversion). The value is the canonical form version, currently `1`. |
| `aibom-n:tie_word_embeddings` | Whether the master model ties its output head to the input embedding (`true` or `false`). Formats that do not carry this flag (GGUF) are checked against this value. |

## Derived releases

These properties appear when the ledger was issued for a release derived from a master ledger, and the release was
checked against that master when it was issued.

| Property | Description |
| --- | --- |
| `aibom-n:derived_from:verdict` | Result of the check against the master ledger: `exact` (every slot bit-identical), `requantized` (every slot matches and only the numeric precision dropped) or `modified` (every core slot matches at the same precision, with small changes). |
| `aibom-n:derived_from:origin_sha256` | Origin hash of the master model. This is the same value as the master's component hash and as the ancestor's hash in `pedigree`. |
| `aibom-n:derived_from:mismatched_slots` | Number of master slots that did not match. |
| `aibom-n:derived_from:publisher_pubkey_ed25519` | Ed25519 key that signed the master ledger. |

## Ancestors

These properties are set on each entry of `metadata.component.pedigree.ancestors[]`.

| Property | Description |
| --- | --- |
| `aibom-n:slot_share` | Share of the model's core slots (all except whole tensors and parts) that come from this ancestor, from `0.0` to `1.0`. |
| `aibom-n:parameter_weighted_share` | The same share weighted by parameter count. Only set for merged models. |

## Parts

These properties are set on each entry of `metadata.component.components[]`.

| Property | Description |
| --- | --- |
| `aibom-n:component_kind` | Kind of part: `weights` (a weight file, with its SHA-256 as recorded at issue), `tokenizer_vocab`, `tokenizer_merges`, `special_tokens`, `chat_template`, `tokenizer_config`, `config`, `generation_config`, `remote_code`, `pickle` or `executable`. |
| `aibom-n:canonical_sha256` | SHA-256 of the part's canonical form, which ignores formatting that does not change behaviour (key order, whitespace, file layout). The component's `hashes` hold the hash of the raw bytes. |
| `aibom-n:files` | Comma-separated files (or GGUF metadata keys, prefixed `gguf:`) that the part was read from. |

## Use in SPDX 3.0.1

The SPDX 3.0.1 export of the reference implementation describes the model as an `ai_AIPackage`. It carries the same
property names and values in an `extension_CdxPropertiesExtension`. The ledger, manifest, parts list and inclusion
proof are `software_File` elements related to the model by `hasEvidence`. Ancestors and the master of a derived
release are `ai_AIPackage` elements the model is `descendantOf`.

## Example

The example below is shortened from the published ledger for `Qwen/Qwen2.5-1.5B-Instruct-GGUF` (q4_k_m) checked
against `Qwen/Qwen2.5-1.5B-Instruct`.

```json
{
  "type": "machine-learning-model",
  "name": "Qwen/Qwen2.5-1.5B-Instruct-GGUF@91cad51170:q4_k_m",
  "properties": [
    {"name": "aibom-n:spec", "value": "aibom-n/0.2-draft"},
    {"name": "aibom-n:ledger_sha256", "value": "5c25754c…"},
    {"name": "aibom-n:ledger_level", "value": "slot"},
    {"name": "aibom-n:slots", "value": "251335"},
    {"name": "aibom-n:slots:ffn", "value": "250880"},
    {"name": "aibom-n:sketch:canonical_version", "value": "1"},
    {"name": "aibom-n:derived_from:verdict", "value": "requantized"},
    {"name": "aibom-n:derived_from:mismatched_slots", "value": "0"}
  ]
}
```
