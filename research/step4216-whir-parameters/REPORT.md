# Step 4.2.16 — fixed WHIR parameter comparison

90/17 completed the real L60/T64 Block, integer comparisons, functional negative
controls and independent saved-proof verification. The unchanged 32/10 baseline
was reused and its original proof passed the new verifier. Fixed 128/20 was
rejected by the existing backend during model construction; no parameters were
changed to make it run.

These are requested WHIR configuration targets, **not an assessment or
certification of the complete proof system's achieved security**.

## Source and execution scope

* Baseline: 9b9b888c45762e11596141279f984f8d4463bbfe.
* Tested executable source: 1c3442583a342868e9c84268ef16b84a0e8848ab;
  tree 1e5cdf30d35ab1cbfcc7b7b46a57c91781a6147c.
* Same real GPT-2 124M Block0 weights and input, L60/T64, Q12 public I/O,
  existing mixed rounding, Q15 probabilities, unchanged masks/constraints.
  Checkpoint and static fixture pins are preserved in the prior report.
* Same authorized machine, Release, CPU affinity0–15, PCS16 threads,
  other computation serial. No T512 or performance optimization.
* Changes are test-fixture parameter selection, feature-gated Core constructor
  diagnostics/audit, parameter field documentation and research material.
  No operator, graph, transcript, proof encoding, dependency or backend changes.
  Documentation/results added after the tested source do not change executables.

## Measured comparison

| Metric | 32/10 (reused) | 90/17 | 128/20 |
|---|---:|---:|---:|
| Commit (s) | 1.159070785 | 1.151200103 | N/A |
| Inference (s) | 2.365986370 | 2.362275686 | N/A |
| Prove (s) | 27.710697049 | 293.091345410 | N/A |
| Verify (s) | 0.884240594 | 1.807322694 | N/A |
| Static PCS Commitment count / s | 34 / 1.031359529 | 34 / 1.024694731 | N/A |
| Prove PCS Commitment count / s | 370 / 6.132808258 | 370 / 6.152613032 | N/A |
| Prove PCS Opening count / s | 604 / 12.793728498 | 604 / 278.054698390 | N/A |
| Proof bytes | 10,850,222 | 27,321,246 | N/A |
| Normal peak (KiB) | 1,055,880 | 1,110,560 | N/A |
| Peak including controls (KiB) | 2,251,464 | 2,318,092 | N/A |
| Prove multiplier | 1.000 | 10.576830 | N/A |
| Proof bytes multiplier | 1.000 | 2.518036 | N/A |

The 32/10 full run is the prior accepted final64-model-2 log at executable source
6ebdf27485f1a55ce35e1b0592a84881afe383ec. Its default production behavior is unchanged.
This round replays its actual saved proof; it does not label the old timing as a
fresh benchmark. These are individual observations, not confidence intervals.

Static Commit and Prove PCS times are separate. Inclusive PCS Opening time rose
from 12.793728498s to 278.054698390s; this is where the recorded time increase is
concentrated. No finer attribution to internal sub-operations was measured.
Nested Range/Lookup/operator times must not be added again to Prove.
Verifier initialization/static authentication is separate from Verify, matching
the prior measurement convention. Raw logs retain both.

## Operator proving times (seconds)

| Scope | 32/10 | 90/17 |
|---|---:|---:|
| LN1 | 2.094676457 | 58.590433027 |
| QKV Linear | 0.446699191 | 3.654063188 |
| Score relation | 2.814013252 | 7.026120858 |
| Q/K operand ranges | 1.314552991 | 4.884941159 |
| Softmax (inclusive) | 5.839647880 | 41.799398145 |
| Attention x V | 0.645373989 | 2.048220994 |
| Attention output projection | 0.226506081 | 0.856989799 |
| Residual1 claim | 0.000794349 | 0.000812549 |
| LN2 with shared Rescale (inclusive) | 3.391316596 | 84.928049215 |
| LN2 relation only (nested) | 2.244803416 | 69.678804138 |
| MLP c_fc | 0.448973929 | 1.980104542 |
| GELU | 8.663533081 | 78.406103700 |
| MLP c_proj | 0.441807860 | 3.104562477 |
| Final Rescale + Residual2 (inclusive) | 1.298880186 | 5.727592186 |

The LN2-relation row is nested inside LN2-with-Rescale. Score relation, operand
ranges, QKV Linear and LN1 are shown separately rather than also summing the
inclusive Score/QKV wrapper. All recorded subscopes and verifier timings are
available in [operators.csv](operators.csv), with PCS counters in [pcs.csv](pcs.csv)
and full structured measurements in [results.json](results.json).

## Fixed 128/20 rejection

The actual Gpt2Block constructor attempted the requested pair and returned an
error before Commit. The preserved backend diagnostic is:

    Parameters { version: 1, num_variables: 14, security_bits: 128, pow_bits: 20 }
    PowBitsExceedBudget { required: 32, budget: 20 }

The test then reported, at
models/gpt2-124m-block/tests/causal_softmax_model.rs:800:47:

    called `Result::unwrap()` on an `Err` value: "backend"

Exit101 is recorded as a failed requested configuration, not a successful model test.
No 128/20 C/I/P/V, proof, output comparison, memory benchmark or replay exists.
The required/budget values above are the library's diagnostic, not an independent
security analysis, a proposed parameter change, or a recommendation to use32.

[REFERENCES.md](REFERENCES.md) pins the zkIE main 90/17 boundary use and official
Plonky3 128/20 benchmark. The official benchmark's field/extension/folding
instance differs; copying its requested pair does not make the backends equivalent.
No alternative backend or automatic parameter adjustment was attempted.

## Parameter propagation, binding and compatibility

The existing ModelParameters.security/pow fields remain the sole model-instance
source. The benchmark and replay fixture now accept explicit
ZKIE_PCS_SECURITY/ZKIE_PCS_POW values; absent overrides retain32/10.
Component construction uses that pair; shape-derived backends copy it and the
execution pool. There is no per-operator security override.

The full90/17 run and replay audited all constructed backends: variables6 through20,
all version1/security90/pow17. The32/10 replay likewise found only its selected pair.
The ordinary legacy adapters' fixed research defaults are not used by this
real-model path; this work does not change unrelated POCs.

Existing publication binding covers model definition, compiled DAG, static
records and request proof context. Both individual parameter changes were
rejected against the approved90/17 publication. The original90/17 publication
was also rejected when loaded under32/10 in an independent process (expected exit101: "bucket publication identity").
These are interface/configuration checks, not a new proof-mechanism evaluation.

Model-definition encoding version13 and proof-format version26 are unchanged.
For the same32/10 instance, the old proof/publication still verifies.
The selected90/17 configuration intentionally has a different DAG/publication:

* 32/10 DAG: 10a6be6ee729421619c27ccac8977e01efa2b52a73ace29334dc5e64146872e5
* 90/17 DAG: 188cee34a137fca6b1c60f8f0811a07718f02e29ba5f9df7d47b7da568742082

## Integer results and actual tests

* 90/17: full C/I/P/V passed, all49,152 final Q12 integers (including padding)
equal the same independent reference used for32/10. GELU196,608 integers and
11 recorded intermediate stages also match. No new FP32 run was needed for
a parameter-only change.
* Raw unused Score padding rows/keys are canonicalized for the pre-existing
stage comparison, as documented in the baseline; all active L×L scores and
all final output/padding values are compared. This is not a new mask change.
* 41 existing proof-mutation controls,6 rounding controls, request/length/output/
padding controls and2 new parameter-binding controls passed in the full90/17 test.
* 32/10 and90/17 saved proofs passed independent replay. The archive-local replay
scripts were also actually exercised against the same bytes.
* Core PCS execution-resource regression:1 passed,0 failed.
* The regular causal_softmax_model test target contains21 explicitly ignored
real-fixture tests:0 ordinary tests ran. The full/replay tests above were invoked
explicitly; compiling or ignoring this target is not claimed as runtime coverage.
* Release real-model test target compiled; default-feature model Release check
and workspace fmt check passed. Existing warnings are retained in raw logs.
* No complete Workspace or T512 rerun this round: no protocols/algorithms changed,
and this task is limited to the fixed T64 configuration comparison.

## Evidence and directory review

[REPLAY.md](REPLAY.md) gives the actual entrypoints and archive procedure.
[artifact-hashes.json](artifact-hashes.json) lists original logs, proof/publication,
public Q12 input/output, length/bucket, frozen verifier binary, source archive and
pins. Large artifacts remain in the authorized internal archive, not Git.
Original failed128/20 and cross-configuration rejection logs are preserved
separately from successful runs. Prior evidence is untouched.

Start and pre-submit reviews used the existing architecture/directory rules:
Core owns generic PCS diagnostics, Models owns instance fields and the fixture,
Research owns the comparison and collector. Graph/Engine and all operator
implementations are unchanged. No new Rust module, protocol, dependency or
production export is introduced; the audit is research-test-hooks gated.
The directory inventory and research index include the new report folder.
No architecture norm changed, so the private design document was not edited.

Remaining limitation:128/20 is unsupported by this unchanged backend instance;
a decision to alter parameters/backend is outside this fixed experiment.
32/10 remains the default;90/17 is an explicit comparison, not a recommendation
based on an end-to-end security assessment. PR remains open for Review.
