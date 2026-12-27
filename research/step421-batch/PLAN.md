# Step 4.2.1 supplement: LayerNorm batching and precision

Base: f27e883b0a37cba8cdcfebefada2491d7ed20801. Scope remains real GPT-2 Block 0 LN1. Preserve the floor/sqrt/floor integer specification and the fixed security parameters. Finish a Q12 instance-configuration path, fixed-power-of-two floor constraints, real-data batching, targeted tests, independent proof verification, and Release measurements.

The candidate layout places all tokens in every 256-lane feature-chunk polynomial, with one committed A vector and one B vector shared across all graphs. Mean and scale graphs connect the same inputs to these vectors; output graphs use the same roots. Two, 16, 32 and 64 tokens are measured from the same native 64-token capture, rather than repeating a two-token proof. Row-vector elements occupy one feature coordinate each; remaining vector lanes are padding, range-checked but unused.

The relevant Graph executor and arithmetic components now accept the 256- and 512-lane backends, preserving the existing 256-lane protocol versions and selecting distinct 512-lane versions. A 512-lane relation graph has been proved and verified, and the 512-token model layout has been compiled and committed. No 512-token Model inference, end-to-end proof, resource measurement, or performance claim is made.

Follow the project's test strategy: run new and directly affected protocol and negative tests, compile the workspace, and report exactly what was run. Compare like-for-like Release runs with the same test hardware and security parameters; the previous debug result is context, not a protocol-speedup comparison.

Completed at the recorded source revision: 2/16/32/64-token Q12 Model proofs, 64-token independent verification, targeted protocol/negative tests and Release Workspace build. The additional Release Workspace test-target compile limitation in the legacy reduced model is recorded in RESULTS.md. Wait for review; do not start a later operator.
