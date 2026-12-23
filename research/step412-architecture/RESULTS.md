# Step 4.1.2 verification record

The original comparison baseline is `fd4a0ef6fa3f64f8085a2f77943686feae36983c`.
The measured implementation commit is `d07b3dc497daf70c9996dee4f8d86513ef605549`; the final report
commit changes documentation/evidence only. The isolated proof test uses seed
7, 3 tokens, hidden width 4, two heads, MLP width 16, Q8, 256 lanes, 32-bit
experimental security and 10 proof-of-work bits.

The baseline and new samples used the same isolated host/allocation, debug
profile and disabled incremental compilation. Commit includes model
construction and fresh static commitments; Inference includes context lookup; Prove receives the matching
integer context; Verify is the full verifier. Peak RSS covers the whole test,
including repeat verification and negative cases. The samples are single
observations, not a statistical performance guarantee.

| Metric | Baseline | This refactor | Change |
| --- | ---: | ---: | ---: |
| Commit | 117.324 ms | 117.694 ms | +0.32% |
| Inference | 185.616 ms | 185.868 ms | +0.14% |
| Prove | 399.275 s | 397.423 s | -0.46% |
| Verify | 47.714 s | 47.670 s | -0.09% |
| Proof | 63,471,114 B | 63,471,114 B | unchanged |
| Whole-test peak RSS | 592,280 KiB | 591,240 KiB | -0.18% |

The full Model test includes valid round trips and rejection of incorrect graph
identity, input, output, static and intermediate commitment, missing/replaced
proof item and wrong opening. Per-node timing and node manifests are in the
sanitized `benchmark.txt`; matched per-node single-sample values are in
`node-comparison.csv`. Individual node deltas are noisy and do not establish
statistical performance changes. Raw artifacts remain in the authorized
artifact directory; `RAW-SHA256SUMS` records their basenames and hashes.
Committed sanitized evidence is listed in `SHA256SUMS`.

The baseline and new saved Proof have SHA-256
`6529b4125a4a70d345dfaea20db3f4d3fad5cfc93e38fb6e8783f60e9e6c0933`;
the associated statement SHA-256 is
`e102c2e4ff50782bfb948d69daba17000137d31346664e3253e0377488e58525`.
The approved ProofDAGId is
`4f0a2113d4c86f6012f097a94b7ce1b6890afeab87ed63476688f1a31a82d2e1`.
Old and new saved proofs were each checked by a fresh process using the same
verifier implementation, without re-running inference. This is not an
independent proof implementation or a formal security audit.

The frozen implementation workspace regression reported suites=68 passed=204 failed=0 ignored=0 measured=0 filtered=0.
It includes Graph claim tests for shared data, distinct evaluation points,
Virtual Claim routing and merging, conditional edge tests, complete Model
proofs, negative fixtures and documentation tests. The owning model crates and
historical compatibility entries both run, so some tests are deliberately
duplicated. The delivery handoff records the outcome and raw log hash of a separate
complete run on the exact report commit.

A separately implemented integer replay matched 520 stage vectors over 20
seeds with generated and independent inputs.

Core was also copied out of the workspace and built independently. Its
standalone example successfully ran affine, range, Boolean and pointwise-product
roundtrips, and its Cargo dependency tree contained no Graph, Engine or model
crate. A source text scan also found no higher-layer imports in Core or model
names in Engine; this scan is not a proof of architectural independence.
The generic Engine timing runner was checked with a real arithmetic Model,
a separate verifier and a wrong-statement rejection. Scheduler tests cover
normal dispatch, observations and failure propagation.

During development, the first offline attempt used the wrong Cargo source
configuration. Two later `--no-run` attempts failed on inner documentation
comments in compatibility inclusions; those were fixed and the failures kept
outside the public tree. An early test-name filter selected no tests and is not
counted. One timing attempt could not start because the host lacked the
requested time command; the measured run uses the same child-process wall/RSS
method as the previous research runner.

The serialized proof remains near the experimental 64 MiB encoding cap.
The full block remains the reduced Q8 research configuration. The proof
backend uses experimental security parameters. No native FP32 equivalence,
production security, full cryptographic security audit or general support for
alternate model dimensions is claimed. The Core protocol versions still use
WHIR/Goldilocks-specific types; legacy POC opening coverage is not complete
per-claim closure. See `IMPLEMENTATION.md` for further boundaries and
`reproduce.sh` for commands.
