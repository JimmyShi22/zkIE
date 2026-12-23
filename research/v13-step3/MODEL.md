# One causal attention row: research Model

This is a restricted Phase I Step 3 Model, not acceptance of Step 3 as a
whole. It has one public integer scalar query and 256 static one-dimensional
keys and values. The verifier-owned valid prefix is 1..256; it represents one
causal attention row. The integer score is query × key, followed by row
maximum, half-even rescaling, fixed EXP table and constrained zero tail,
per-item half-even normalization, then a dot product with the original
quantized V. The Mask is public and reconstructed by the verifier; invalid
positions are proved to have zero probability.

The configuration fixes score fraction bits 27, EXP input fraction bits 4,
EXP output and probability bits 22, and V fraction bits 12. The table is the
256-entry interval-audited table recorded in LOOKUP.md. EXP table contents and
static key/V commitments must be registered and trusted by the verifier.
The verifier is configured with the approved graph ID and rejects other IDs;
the ID must come from trusted registration rather than an untrusted proof.
The shared maximum C is computed in the integer graph, committed dynamically,
and checked against all positions plus a valid maximum hit. The model has no
FP32 Hint input. It is not a GPT-2 QK implementation.

The formal Model API provides Commit, Inference, Prove and Verify. Compute,
Prove and Verify traverse the fixed graph through the generic Engine.
Inference produces request-bound integer max, rescaling, table-branch,
normalization and output witnesses; Prove reuses those values. Protocol
auxiliary data, such as bit decompositions and challenge-dependent inverses,
are constructed during Prove. The static numeric port contracts and graph
template are frozen before static commitments; the registered graph ID
includes those commitments. The full public statement and the Q/K/V/table,
score, mask, intermediate, C, Z, T and Y commitments are bound into each
component transcript before that component samples challenges. DataNode
helpers perform static/dynamic PCS openings; component code orchestrates
those openings.

The fixed input domain is query in [-8,8], valid length 1..256, static key
absolute value below 2^35 and static V absolute value below 2^15. The fixed
masked score is -2^40, below all valid scores in this domain. Empty rows and
inputs outside the domain are rejected. No table-outside value is silently
accepted: the proved index/zero branch covers the supported signed range.

For no-wrap reasoning, the score magnitude is below 2^38. The masked score
is at least -2^40, and the centered difference magnitude is below 2^41.
For 256 items, T <= 2^22 and A <= 2^30; the normalization product A·Y is
at most 2^52. The dot-product magnitude is below 2^45. Signed range checks,
branch constraints and the fixed static bounds are necessary for these
integer interpretations. The concrete components and algebraic bounds remain
research code and have not received an independent protocol review.

The separate tests exercise 1, 128 and 256 valid keys, a zero-tail boundary,
repeated maxima, negative and positive half ties, invalid lengths/ranges,
changed query/output/table/maximum/remainder commitments and missing component
proofs. A test serializes and deserializes the proof before independent
verification. Reusing an exact request context avoids re-running the integer
model; changing the query causes a new Compute.

## Important gaps

- This Model covers one query row. A separate two-row research Model is
  described in MULTIROW.md; neither proves full GPT-2 QK.
- The proof graph routes each operator boundary to a committed DataNode.
  Verification audits an authenticated opening for each operator/root
  boundary. Internal sumcheck and lookup rounds remain inside composite
  research nodes rather than being individually represented in the DAG.
- The static-error budget here describes exact execution of the integer
  model. It is not a bound on real GPT-2 or native FP32 error.
- The real-data checks feed quantized captured Softmax scores as the static
  one-dimensional keys with query 1. They do not reconstruct or prove the
  original GPT-2 QK projection. P×V is reconstructed offline from same-forward
  FP32 P and V, not captured from a native attention kernel.
- The experiment uses 32-bit research security parameters, not production
  parameters; the proof system and serialization are unaudited and no privacy
  guarantee is claimed.

Run on the designated test machine, with the required coordinator grant:

```sh
cargo test --offline --locked --workspace -- --test-threads=2
cargo test --offline --locked -p zkie-poc-mul --test v13_attention_research -- --nocapture --test-threads=1
cargo build --offline --locked -p zkie-poc-mul --example v13_attention_real_row
python research/v13-step3/captured_model.py --capture "$CAPTURE" --case random_0_512 --layer 0 --head 0 --row 127 --component 0 --binary "$BINARY" --output "$OUTPUT"
```

The capture manifests and arrays stay outside the repository; the scripts
validate their hashes. A separately generated exact-integer fixture and the
small static EXP table are included under results.

## Captured-score runs

Two retained result records cover one row from each of layers 0 and 1. Each
compares the model integer outputs item by item with the independent integer
reference (zero differences), and compares against same-forward captured FP32
P and V. The records include the binary hash; updated runs use the current
operator-boundary audit and committed final output. The field named `native_attention` is an offline float64 P×V reference,
not a captured native kernel result.

| Captured row | Valid | Max probability error | Row L1 | P×V absolute error | Zero-tail entries |
| --- | ---: | ---: | ---: | ---: | ---: |
| layer 0 / head 0 / row 127 | 128 | 0.0009938 | 0.0145287 | 0.000003618 | 0 |
| layer 1 / head 1 / row 255 | 256 | 0.0017974 | 0.0135402 | 0.0012161 | 76 |

Detailed records, capture/manifest hashes and binary hashes are in
`results/captured-final-l0h0-mask128.json` and `results/captured-final-l1h1-mask256.json`. Earlier runs are retained alongside them.
These are sample measurements, not worst-case bounds, and use the 4-bit EXP
input grid specified above rather than the separately measured 8-bit grid.
