# T512 baseline checkpoint — historical failed attempt

Current follow-up: [functional baseline](BASELINE.md). The original failure evidence below is preserved.

PR #53 was merged normally at `ea9558e11d0b7bf3b870b2815b575fd2342baa2e`.
The merged tree equals accepted `1b510514fbaeadaa2303d0e8005d86ee52453db3`.
The new work is tracked in PR #55. No performance optimization has started.

Tested source: `9664fb7` (exact commit/tree and binary hash retained in the internal replay evidence).
Only the captured-data test entry was parameterized; production code is unchanged.
The existing `real_60_independent_bucket_model` test name is retained for command compatibility;
`ZKIE_BLOCK_LENGTH=500` and `ZKIE_BLOCK_INPUT` select the new fixture.

The pinned GPT-2 checkpoint performed one native FP32 forward pass over 500 tokens.
An independent integer reference generated all stages and padded them to T512.
Reference output versus same-run native FP32: MAE 0.002689731355309656,
Max 0.102569580078125, P99 0.010993020534515396,
P99.9 0.0459337797164911, RMSE 0.004176395103576201.
These are offline reference results, not accepted Model outputs.

Release test-target compilation passed. The full Model attempt initialized only
T512, reporting Query/Table/Multiplicity domains 4194304/262144/262144.
Commit completed in 1.262547563 s with 32 PCS commitments. Inference returned
`matmul tensor range` at the test's `m.inference(&input, &c).unwrap()` call.
The failure originated in Graph `node/op_node/batched_matmul/mod.rs` input-range validation.
No Prove, Verify, independent proof replay or final Workspace regression completed.
No T512 proof exists from this attempt.

The independent QKV reference has one Q and 36 K values outside signed 28 bits.
Q min/max: -135411652 / 131166109. K min/max: -167640959 / 150270983.
The current legal interval is [-134217728,134217727]. This is a rejected input
contract, not evidence of a cryptographic defect. The original data is retained;
no input filtering, clamping, precision change or relaxed check was applied.

A larger operand contract also affects the certified Score and downstream
Softmax capacity contract; merely widening a constant is insufficient. A decision
has been requested on instance-configured operand ranges and complete downstream
capacity revalidation. Until resolved, the unoptimized T512 baseline and all
subsequent optimization/final acceptance remain pending.

Research scripts are isolated under this directory; Models contains only the
existing test-entry adaptation. Core, Graph, Engine and production Model are unchanged.
The baseline T64 evidence remains valid for the unchanged production tree.
Large captures, binaries and logs remain internal; artifact-hashes.json identifies them.
