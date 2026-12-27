# Step 4.2.3 P0 — Tensor range proof

Baseline: `35633bbb9ab18ed0cb892c8806399ffe4278d839`. Replace range bit-plane organization with a shared Core tensor range protocol. Retain all existing integer bounds, precision, proof obligations, security parameters and direct QKV Claim routing.

- Commit offset bits in power-of-two chunks within the current WHIR table limit. Check tensor-wide Booleanity and weighted reconstruction, merge both bit-tensor claims, and authenticate the resulting claim through the existing DataNode opening boundary.
- Bind the width, lower bound, chunk layout, source identity, request and protocol version. Reject bad values, invalid bits, malformed chunks, incorrect reconstruction and altered claims. No bit-axis padding is introduced; existing source-tensor padding remains subject to its view and range constraints.
- All existing Core/Graph range users share the implementation. Keep the graph and model paths generic and preserve all source Claim routing, including zero intermediate QKV openings.
- Compile Debug/Release Workspace test targets; run affected protocol tests and the real 64-token Model through Commit, Inference, Prove and Verify. Check the saved proof in a separate process, run negative controls and compare same-host, same-thread Release metrics with the baseline.

See [the experiment](../../research/step423-p0-range/README.md). This remains Step 4.2.3 and does not include Softmax or a PCS backend redesign.

The P0.1 engineering follow-up and its acceptance evidence are documented in [the performance report](../../research/step423-p01-performance/RESULTS.md).

The serial-only P0.1 follow-up is documented in [the serial report](../../research/step423-p01-serial/RESULTS.md).
