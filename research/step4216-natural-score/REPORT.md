# Natural Score and Softmax range work

Status: final executable source passed both real-model tests, saved-proof replay and Workspace regression. Baseline:
4bc5b3f3a8f2979a64ca3a9727b9baaf36af2bb7. Prior proofs and evidence are retained.

The candidate derives the Score interval from authenticated Q/K signed29
ranges and the checked 64-term MatMul. It removes the separate Score range
proofs while retaining the operand proofs and the virtual Score claim. The
configured C interval, public mask sentinel, wide clipped-rescale, endpoint
tag, existing remainder bit and table prefix are bound to the new graph and
proof versions. The final public Q12 output remains the same integer model;
the masked Score sentinel intentionally changes. See MATHEMATICS.md for the
conditional lifting arguments, field and host bounds, and composition duties.

Local checks completed during development: native row and row-to-tensor
bounds; endpoint remainder bit binding; wide source-claim and heterogeneous
Lookup composition; changed request, table, axis, precision, flag and remainder
negative checks; signed29 MatMul and mask endpoints; Q10/Q12/Q14 component
roundtrips; a real T16 Block roundtrip; and a 60-token inference/output check
on an intermediate source. The initial Q10 component run found an oversized
historical test table domain; the fixture dimension was derived from the real
table length and the three-precision retry passed. Logs distinguish the
intermediate source from final acceptance. Earlier untagged component timings
are not a like-for-like comparison of the final candidate.

The original untagged Lookup retains its caller-owned index and padding
obligations. The new tagged path uses independent transcript challenges for
the valid-row and endpoint markers and a verifier-owned prefix. The endpoint
relation reuses the previously constrained remainder bit. Verification returns
its Score claim only after a backend- and request-bound Lookup receipt; the
Graph must then close it against the public mask and upstream MatMul.

Directory precheck: v1.5 Gist, workspace and directory inventory reviewed.
Core owns generic math/Lookup/range relations, Graph owns Softmax composition,
Models own configured bounds, Engine remains unchanged. Research programs and
historical candidate checkpoints are separate from the formal Model entry.



## Final real-model comparison

Both runs used the same real GPT-2 Block 0 inputs and weights as the baseline,
L=60/T64 or L=500/T512, Release, CPU 0–15, PCS 16 threads and otherwise
serial execution, with 32-bit research / 10-bit PoW configuration. The test
source was `0ea1bdb1da11235a301c28f06b1d20ab9aaff504`, tree
`fbd47e23ad733201d64b095f357c809826837c13`; the report-only commit is later.
These are single measurements, not statistical performance guarantees.

| Metric | T64 baseline | T64 new | T512 baseline | T512 new |
|---|---:|---:|---:|---:|
| Commit (s) | 1.162316 | 1.159815 | 1.260899 | 1.263494 |
| Inference (s) | 2.198607 | 2.373588 | 18.780128 | 17.446669 |
| Prove (s) | 25.475518 | 21.272442 | 568.672568 | 265.031233 |
| Verify (s) | 0.863712 | 0.849596 | 2.950755 | 2.191218 |
| Dynamic PCS commitments | 360 | 353 | 823 | 634 |
| PCS openings | 591 | 603 | 1052 | 882 |
| Range proofs | 92 | 92 | 92 | 92 |
| Claim merges | 321 | 302 | 784 | 583 |
| Proof bytes | 10,462,487 | 10,327,560 | 32,777,432 | 25,042,207 |
| Normal process peak (KiB) | 1,041,864 | 1,054,156 | 12,908,572 | 10,218,368 |
| Score prove (s, inclusive) | 6.646551 | 3.856756 | 224.134335 | 25.620000 |
| Softmax prove (s, inclusive) | 3.809721 | 2.333891 | 239.662998 | 133.560000 |
| EXP Lookup prove (s, inclusive) | 3.652 | 2.259405 | 236.852 | 131.764 |

Static commitments were 34 for T64 and 32 for T512 in the new run. T64
has 12 more openings overall despite fewer commitments; no claim of universal
opening reduction is made. Counts and timings are nested instrumentation and
must not be added across scopes. The Score output-contract range scope fell
from two proofs, 2.773 s / 198.564 s, to zero; Q/K operand ranges remain two
proofs at 1.310 s / 10.637 s. EXP Lookup and Score/Softmax times are
inclusive. Normal peak is measured before mutation controls; the full test
including controls peaked at 2,221,168 KiB / 10,218,368 KiB.

### EXP range scopes in the new run

| Scope | T64 count / seconds | T512 count / seconds |
|---|---:|---:|
| remainder | 1 / 0.825978 | 1 / 59.327231 |
| row-high0 | 1 / 0.005324 | 1 / 0.008477 |
| row-high1 | 1 / 0.002432 | 1 / 0.008498 |
| row-low | 1 / 0.032093 | 1 / 0.190112 |
| row-slack | 1 / 0.027579 | 1 / 0.139512 |
| tail-gap | 1 / 0.053811 | 1 / 3.612240 |
| tail-high | 1 / 0.055032 | 1 / 3.601903 |
| tail-low | 1 / 0.543014 | 1 / 39.763087 |

The previous EXP clipped-rescale scope was 4 ranges taking 3.181103 s /
225.809499 s. The new row/high/tail/remainder scopes replace, rather than
simply remove, constraints; the tagged Lookup and reused remainder bit also
incur proof work. See the inclusive EXP times for the actual net effect.

## Verification and reproducibility

* The real Model entrypoint completed Commit, Inference, Prove, Verify and
  separate-process verification of the same saved proof at both sizes.
  Final output and recorded intermediate reference comparisons passed:
  49,152 T64 and 393,216 T512 output integers including padding. The active
  score, probabilities and other recorded intermediates matched their frozen
  reference. The masked score sentinel deliberately changed from -2^60 to
  -2^62; sentinel representation is not asserted byte-identical.
* Each model run reports 41 proof-mutation controls, rejection of old proof
  identity, wrong length/output/padding/cross-context, six rounding-binding
  controls, table-clip/publication binding and two PCS parameter controls.
  Final-source configured Score/reference test passed (49,152 outputs).
  Component and boundary tests, including signed29 extremes and C bounds,
  were also exercised; some local prototypes predate the frozen source.
* `cargo test --workspace --all-features --release --locked --offline`:
  111 suites, 341 passed, 0 failed, 53 explicitly ignored. The two normally
  ignored full Model tests and their independent verifier tests were run
  separately above; ignored historical tests were not all run. `cargo fmt
  --all -- --check` passed. Compiler warnings remain, without test failures.
* The model definition and proof formats changed to v15 and v28 respectively;
  old saved proofs are rejected. T64 DAG is
  `5791cdd254a84487f735455c7f3b0afd4b4ae7369e901a3608af4575043ca83b`,
  T512 DAG is
  `7a4974a11d27666476c91faaead0a31eba1de83abae3f7b584b12d4d67c87499`.
  Configured research parameters do not establish the end-to-end security level.
* Internal evidence includes each saved proof, public input/output, request,
  publication, static-fixture pins, saved verifier executable and replay
  scripts, raw logs and checksums; large artifacts are not committed. The
  manifest SHA-256 is
  `8a068b36f6daf60d07d0853c35b6e509c51c15384c5d7196b6e9f98063ea4dbb`.
  To reproduce on the authorized test environment, restore the pinned fixture
  paths recorded in the internal environment files and run the matching
  `replay-final64.sh` or `replay-final512.sh`; each invokes the saved verifier
  binary with `independent_bucket_saved_proof_verifier --exact --ignored
  --nocapture` using the corresponding saved proof and publication.

## Architecture and limitations

The pre- and post-change directory check used the existing v1.5 workspace and
inventory rules. Core contains the reusable bounded-limb, bit and tagged Lookup
relations, Graph composes them and binds DataNode/claims, Models supply instance
limits, and Engine has no model-specific addition. The proof still retains
necessary row, tail, remainder and Lookup witnesses/commitments. No T16/T512
full comparison outside the stated T64/T512 cases is claimed; old proofs are
not format-compatible. Resource release and remote PR verification are tracked
in the internal delivery record after this report commit.

### Additional inclusive timing counters

| Counter (s) | T64 baseline | T64 new | T512 baseline | T512 new |
|---|---:|---:|---:|---:|
| PCS commitment in Prove | 5.614340 | 4.446740 | 141.115086 | 62.819459 |
| PCS opening in Prove | 12.014050 | 10.278396 | 248.036163 | 120.872243 |
| Range proof | 20.972262 | 16.594619 | 541.457568 | 224.584123 |
| Claim merge | 1.796189 | 1.349434 | 46.664576 | 18.410566 |
| Softmax Verify | 0.081660 | 0.091385 | 0.714065 | 0.448334 |
| Score Verify | 0.174419 | 0.147119 | 0.820575 | 0.317885 |

These counters are inclusive, not independent phases; the range and PCS
figures overlap. Per-scope range timings are listed above.
