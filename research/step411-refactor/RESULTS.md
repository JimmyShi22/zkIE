# Step 4.1.1 measured evidence

The frozen measurement commit is
`05594a5673e7fc8d25338ae192ab051a9d6f8c8a`, tree
`7338b3c9ba4c5ea50e1432cfb48cac03b33befdd`. A complete offline workspace
regression passed 177 tests with no failures, ignored or filtered tests,
including the full graph and full Model proof tests and doctests. The earlier
mixed-source failure is separately retained and explained in README.md.

One isolated debug-profile run on the same reduced model and host used seed 7,
sequence length 3, hidden width 4, two heads, MLP width 16, Q8, 32-bit research
security and 10 proof-of-work bits. Incremental compilation was disabled for
the refactor build; the baseline used its default incremental build setting.
Timings are single observations, not a statistical performance guarantee.

| Metric | Baseline f609a424 | Refactor | Change |
| --- | ---: | ---: | ---: |
| Commit, including Model construction | 117.733 ms | 117.324 ms | -0.35% |
| Inference, including context lookup | 184.885 ms | 185.616 ms | +0.40% |
| Prove | 397.226 s | 399.275 s | +0.52% |
| Verify | 47.652 s | 47.714 s | +0.13% |
| Proof bytes | 63,471,114 | 63,471,114 | unchanged |
| Whole-test peak RSS | 591,588 KiB | 592,280 KiB | +0.12% |

The measurements do not show a material regression in these two samples.
The whole-test peak includes repeat verification and negative fixtures.
Per-node timings and stage manifests are retained in `frozen-benchmark.txt`.
The isolated test passed wrong identity, input, output, static and intermediate
commitment, missing/replaced proof item and incorrect-opening checks.

The resulting proof and public statement have exactly the same SHA-256 as
the baseline proof and statement respectively:
`6529b4125a4a70d345dfaea20db3f4d3fad5cfc93e38fb6e8783f60e9e6c0933` and
`e102c2e4ff50782bfb948d69daba17000137d31346664e3253e0377488e58525`.
ProofDAGId remains
`4f0a2113d4c86f6012f097a94b7ce1b6890afeab87ed63476688f1a31a82d2e1`.

A new process verified the saved proof in 47.685 seconds, without rerunning
inference. It uses the same verifier implementation, not an independent proof
implementation. A separately implemented Python integer replay matched 520
stage vectors over 20 seeds with both generated and independent inputs.

A second complete regression is required after this report is added, on the
exact tree to be published. Its raw log and hash are recorded in the delivery
handoff. Source code is unchanged between the measured and reported trees.

The proof backend and parameters are experimental, not production security.
The supported full model remains fixed-size; alternate packed reduction widths
have numerical unit coverage only. Propagated intervals remain conditional on
component constraints. The serialized proof remains near its 64 MiB cap.
See README.md and docs/v13-workspace.md for backup and architecture boundaries.
