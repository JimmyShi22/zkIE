# Step 4.2.1 supplement: LayerNorm batching and precision

Base: f27e883b0a37cba8cdcfebefada2491d7ed20801. Scope remains real GPT-2 Block 0 LN1. Preserve the floor/sqrt/floor integer specification and the fixed security parameters. Finish a Q12 instance-configuration path, fixed-power-of-two floor constraints, real-data batching, targeted tests, independent proof verification, and Release measurements.

The candidate layout places all tokens in every 256-lane feature-chunk polynomial, with one committed A vector and one B vector shared across all graphs. Mean and scale graphs connect the same inputs to these vectors; output graphs use the same roots. Two, 16, 32 and 64 tokens are measured from the same native 64-token capture, rather than repeating a two-token proof. Row-vector elements occupy one feature coordinate each; remaining vector lanes are padding, range-checked but unused.

The current Graph executor and several underlying relations remain fixed to 256 lanes. Consequently the present implementation cannot execute 512 tokens and explicitly rejects that configuration; supporting 512 in one polynomial requires parameterizing those components and binding the backend dimension. This is an outstanding acceptance limitation, not an extrapolated test result.

Follow the project's test strategy: run new and directly affected protocol and negative tests, compile the workspace, and report exactly what was run. Compare like-for-like Release runs with the same test hardware and security parameters; the previous debug result is context, not a protocol-speedup comparison.
