# Recording a weight check in CycloneDX

A release (for example a quantized copy) can be checked slot by slot against the signed AIBOM-N ledger of its master.
Existing CycloneDX fields (1.6 and later) hold the result; no new CycloneDX field is needed. This pattern was
discussed with the CycloneDX maintainers in
[CycloneDX/specification#1307](https://github.com/CycloneDX/specification/issues/1307). A worked example for the
official GGUF q4_k_m release of Qwen2.5-1.5B-Instruct is attached to
[this comment](https://github.com/CycloneDX/specification/issues/1307#issuecomment-8022063475).

| What to record | Where |
|---|---|
| The release that was checked | `metadata.component`, with its SHA-256 in `hashes` |
| Its master | `metadata.component.pedigree.ancestors[]`, with its SHA-256 |
| That a check was made, by which tool, on what | `formulation[].workflows[]` with `taskTypes: ["test"]`; `inputs` are the release and the master's ledger |
| The master's ledger | `formulation[].components[]`, type `data`; the hash is that of the signed `manifest.json` |
| The report | `formulation[].components[]`, type `file`, with its SHA-256; it is the workflow's output of type `evidence` |
| What the check found | `declarations.claims[]`; the predicate names the hash of the release |
| Why that is believed | `declarations.evidence[]`, holding the whole report |
| Differences outside the weights (tokenizer, templates) | `declarations.evidence[]`, referenced as `counterEvidence` |
| Who answers for it, and the score | `declarations.assessors[]` and `attestations[].map[]` (`conformance.score` 1 or 0) |
| The requirement | `definitions.standards[].requirements[]` |

How the producer made the release (for example the quantization) is a separate workflow in `formulation`, as the
producer reports it. The check above is what someone else found afterwards.

## What a reader should check

1. The SHA-256 of the attached report equals the hash of the `file` component.
2. The release hash named in the claim equals the hash of `metadata.component`, and of the file you have.
3. The hash of the ledger component equals the SHA-256 of the signed `manifest.json` it points to.
4. The claim and the score say what the report says.

A report about another release fails 1 or 2. Someone who rewrites the report and every hash made from it gets a
consistent document, so sign the BOM, or repeat the check with the release and the ledger.

## What it does not say

- The check compares similarity sketches, because exact hashes do not survive quantization. It detects parts
  replaced with substantially different weights; small or targeted edits can stay within its tolerance.
- For a copy in another precision, the check cannot tell a pure change of precision from a light fine-tune made
  before it.
- `hashes` of a safetensors release is a hash over all tensors (name, dtype, shape, bytes), not over a file. For GGUF
  it is the file's SHA-256.
