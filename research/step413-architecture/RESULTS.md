# Step 4.1.3 verification record

Baseline `6429025015f3f1cb823dd6e53ea914fbba26dbc0`; measured implementation
`d3cd6518b8f3e78b8a7c97ede09cdc8d6ae21578`. The measurement uses the same host and isolated allocated CPUs, debug
profile, disabled incremental compilation, 3 tokens, hidden width 4, two heads,
MLP width 16, Q8, 256 lanes, seed 7, experimental 32-bit security and 10
proof-of-work bits as the baseline. Commit includes construction and fresh
static commitments; Inference includes matching context setup; Prove uses the
matching integer context; Verify is the full verifier. Peak RSS covers the
whole test including repeated and negative checks. Each column is one sample,
not a statistical performance claim. The Step 4.1.2 baseline at
`6429025015f3f1cb823dd6e53ea914fbba26dbc0` recorded 68 suites and 204
test executions, including legacy duplicate entries. Its previous single
isolated measurement supplies the baseline column below; its raw log is
preserved with the baseline artifacts. The earlier Step 4.1.1 record at
`fd4a0ef6fa3f64f8085a2f77943686feae36983c` reported 177/177, Prove
399.275 s, Verify 47.714 s, a 63,471,114-byte proof and 592,280 KiB peak
RSS. Those earlier numbers are historical context, not this comparison's
baseline. No new Step 4.1.2 baseline measurement is claimed here.

| Metric | Baseline | Refactor | Change |
| --- | ---: | ---: | ---: |
| Commit | 117.694 ms | 123.829 ms | +5.21% |
| Inference | 185.868 ms | 207.719 ms | +11.76% |
| Prove | 397.423 s | 395.141 s | -0.57% |
| Verify | 47.670 s | 47.432 s | -0.50% |
| Proof | 63,471,114 B | 63,471,114 B | +0 B |
| Peak RSS, whole test | 591,240 KiB | 591,772 KiB | +0.09% |

The complete Model test exercised Commit, Inference, Prove and Verify, request
binding, wrong graph/input/output/static and intermediate roots, missing or
replaced proof items and wrong opening rejection. `benchmark.txt` retains
node manifests and timings; `node-comparison.csv` compares 756 matched
events. Individual timing differences are noisy. The final report commit is
separately rerun as a complete workspace; its exact raw log hash is recorded
in the delivery handoff rather than embedded in the commit being tested.

The preceding intermediate implementation workspace regression reported suites=43 passed=150 failed=0 ignored=0 measured=0 filtered=0; it precedes the final primitive-layout error-handling change and is not the final-tree regression. The final-tree regression is recorded separately in the delivery handoff. Shared terminals,
multiple evaluation points, Virtual Claim routing/merge, negative fixtures and
documentation tests ran in that regression. The independent integer replay
matched 520 stage vectors over 20 seeds and two input categories. Core built and
ran outside the workspace; it has no Graph, Engine or model dependencies.

The new approved ProofDAGId is `e6fb089289c2e1ffaa1fa6a64d2bc22c3c87188624d50d6bd0b9b6674502e12d`. The prior baseline ID was
`4f0a2113d4c86f6012f097a94b7ce1b6890afeab87ed63476688f1a31a82d2e1`.
Numeric specification v2 directly binds canonical node configuration and the
Graph compiler enforces its coverage, relation versions and endpoint contracts.
Relation descriptor v2 also binds every instance parameter on merged and
unmerged graphs.
That intentional identity change rejects the old Proof under the new
configuration. The old source revision remains available to verify the old
proof. The new saved Proof was verified in a fresh process with the same
verifier implementation, without inference; this is not an independent
cryptographic implementation.

New Proof SHA-256: `de0af7c887747f5ee26eaed21965114b09065236b0c45000c78e336771114f16`; associated statement SHA-256:
`0133e19299dadebb421281087285b68c774146efebff5462ea46124caaf2670d`. Raw artifact basenames and hashes are recorded in
`RAW-SHA256SUMS`. The large Proof and unsanitized logs remain in the authorized
artifact location. Sanitized evidence files are hashed in `SHA256SUMS`.

The range component was tested with 128, 256 and 512 lanes, and multipoint
reduction with 16, 256 and 512 lanes. Arithmetic ran two effective fixed-point
configurations through all four Model phases, including mixed input/weight
fractions, invalid configuration and cross-configuration rejection. A separate
test uses the same backend and static commitment, changes only fractional
precision, and checks that identities differ and cross-verification fails. The
reduced Block's low-level same-type multiplication instances include multiple
effective precisions; alternate high-level Block precision and shape settings
are deliberately rejected rather than silently ignored.

The primitive-layout targeted checks and Workspace build used the frozen source.

During development the first cleanup test omitted a required terminal; this
was corrected and retested. A module split initially failed on visibility and
was corrected. The first compiler-coverage test detected an incorrect AddMul
port configuration order; it was corrected and retested. The same-data test
initially failed to compile because a commitment lacks Debug; the assertion was
corrected and retested. An incidental filtered
command selected no Engine test; it is not counted. Failure and retest logs
are kept rather than reported as successes.

Add and Mul now own range propagation; other relations retain a centralized
fallback. Broadcast, sum and permutation builders reject invalid dimensions and input slots; low-level arithmetic and square-root builders still assume that their input slots exist. Core still uses concrete WHIR/Goldilocks APIs at several boundaries.
The Block
remains the fixed reduced Q8 experiment, packed builders support limited
layouts, and `Rc` relations do not provide parallel or GPU execution. The
model declarations and samples do not replace enforced runtime range proofs.
There is no claim of native FP32 equivalence, production security or a formal
security audit. Historical reports describe their recorded source revisions.
