# Step 4.2.5.2: virtual claims and commitment inventory

The actual Block path now routes the output, Score, Q/K/V range inputs,
Softmax masking and row/normalization claims through their producer relations.
Causal and active-row masks and the maximum zero operand are public; their
values are derived from the bound shape, request length and fixed rules. The
public output is evaluated by the verifier. See [design](DESIGN.md) for exact
boundaries and [reproduction](reproduce.sh) for the executed entry points.

Tested source commit `520fb6c6a2279207de754f7ad3f2f6204406557c`, tree
`d5f305c74b35a55993e39ae52bf5143fc34c24d5`, on baseline
`dc4286919156d5c9a9941895f9e0d263425b5ce2`. The delivery following this test
adds only documentation and measurement summaries. The test started from a
clean source tree. Hashes for proof, inputs and full logs are in the
[manifest](evidence/artifacts.sha256); large artifacts are retained separately.

## Comparable measurement

Both runs use the same machine and inputs, Release, real GPT-2 124M Block 0,
60 tokens padded to T64, 12 heads, Q51 score, Q14 EXP, Q20 P, Q24 V, Q44
output, 16 PCS threads, 16-core affinity, and 32-bit research security with
10-bit PoW. Each column is one run, not a timing distribution. Peak RSS and
CPU include the measured test process and its negative controls.

| Measurement | Baseline | This run |
|---|---:|---:|
| Commit | 0.368208 s | 0.369927 s |
| Inference | 0.243672 s | 0.237151 s |
| Prove | 21.582162 s | 20.439560 s |
| Verify | 0.629389 s | 0.584966 s |
| Prover PCS commitments / openings | 273 / 423 | 239 / 382 |
| Merge proofs / product sumchecks | 234 / 416 | 226 / 400 |
| Proof | 9,516,613 B | 8,695,256 B |
| Process peak RSS | 592,408 KiB | 554,092 KiB |
| Process CPU | 638.80% | 637.22% |

Softmax proving took 12.607 s, including 12.447 s EXP lookup and 0.072 s
normalization; Score including its upstream proof took 7.158 s and
Attention×V took 0.672 s. These node and protocol timings are inclusive and
must not be added to their parents. Changes in single measurements are not a
statistical performance guarantee.

## Measured commitment and opening inventory

The [scope CSV](evidence/pcs-classification.csv) records all 425 measured
phase/scope/event entries, including times and protocol-level counts. Each PCS
call is attributed exactly once to its deepest active scope; sums reconcile to
the per-phase totals. Scopes are protocol calls, not an individually tagged
counter for every DataNode. Subprotocol durations are inclusive and overlap.

| Prove scope, exclusive of named children | Commitments | Openings |
|---|---:|---:|
| LayerNorm and its relations | 126 | 222 |
| QKV excluding LayerNorm | 0 | 6 |
| Score excluding QKV | 6 | 6 |
| Softmax and its relations | 104 | 145 |
| Attention×V excluding upstream | 3 | 3 |
| Total | 239 | 382 |

The Score and Attention×V scope counts above include protocol-internal range
witnesses, not commitments to Q/K/V or Score themselves. The Commit phase
made 13 static PCS commitments: EXP table 1, QKV static 3, LayerNorm static 6,
and static weights 3. Inference made zero PCS calls. The fresh verifier made
9 commitments in its LayerNorm static authentication path and verified 382
openings; this remaining recalculation is measured, not claimed eliminated.

The full path has no independent commitments/openings for public masks, the
maximum zero tensor, output, Score, shifted/masked Score, P, row sum or
normalization delta; Q/K/V range inputs are reduced to their upstream claims.
This per-tensor statement follows the executed implementation paths, while
scope counters provide protocol-level measured totals. Auxiliary LayerNorm
A/B and Softmax C remain committed and constrained. Current indexed LogUp
still binds EXP output and clipped index at its query interface; RNE/max
internal columns and range bit tensors also retain commitments. These are
current protocol boundaries and candidates for future generic reductions, not
a claim that their commitments are theoretically indispensable. The LN input
terminal remains independently authenticated. A fresh verifier also repeats
static LN authentication as stated above; broader cross-instance reuse is
not established by this run.

## Validation and limits

- Format check, default library check and Debug workspace test-target build
  passed. Release workspace ordinary tests: 91 groups, 261 passed, 0 failed,
  39 previously ignored. Ignored tests are not counted as passed.
- The `Gpt2Block` entry point completed Commit, Inference, Prove and Verify;
  all 49,152 padded output integers matched the independent unpadded reference.
  An independent process loaded the saved proof and commitment and verified.
- The real-model checks rejected wrong bucket/publication, C, mask, EXP,
  score claim, range claim, lookup index, normalization, missing score or range
  item, Attention×V, P merge/reduction, identity, length, output, padding and
  cross-request context. A feature-enabled focused Graph test additionally
  passed the merged virtual P claim and invalid-claim/merge controls.
  Reproduce with `cargo test --locked --offline --release -p zkie-graph
  --features research-test-hooks --lib virtual_probability_claim_is_merged_and_reduced
  -- --nocapture`. A preliminary invocation with `--exact` and an unqualified
  filter selected zero tests; the cited result is the subsequent one-test run.
- The DAG changed from `186f02fab92efcefc29371803fdec43450872cc6f60a938e8da1003d521232c1`
  to `1e7509c1e7471a342b50ae08aedce21d84312a06794e9b404cb79b9dfa8d3079`.
  Block/relation proof encodings were versioned. Old-proof cross-version
  verification was not run and compatibility is not claimed.
- T16/T512 full proofs and subsequent operators were not run. Current LogUp,
  RNE and other retained protocol interfaces were not generalized beyond the
  changes listed above. The 32-bit research setting is not a production
  security claim.
