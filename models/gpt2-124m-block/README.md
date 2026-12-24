# GPT-2 124M Block 0 LN1 experiment

This model covers only the first LayerNorm of Block 0 and all 768 features. It does not implement embeddings, attention, later operators, or a complete GPT-2 block. Both Model interfaces perform Commit, deterministic integer Inference, Prove and Verify. Q8 and Q12 instance configurations are supported; other precision configurations are rejected.

The original `model::LayerNorm` handles two tokens. The `batch_model::LayerNorm` packs all tokens into each feature-chunk polynomial and shares a single A and B vector commitment across its graphs. A 64-token batch uses 192 four-feature chunks. The same native 64-token capture supplies the 2/16/32/64-token experiments. The 512-lane graph components and a 512-token model Commit have separate smoke tests; no full 512-token Model proof has been measured.

The verifier checks the integer calculation and its committed ranges. Native floating-point inputs and outputs are offline calibration and quality data, never execution witnesses. The proof configuration uses experimental security parameters; no FP32 bit-exactness or production-security claim is made.

See [batch design and reproduction](../../research/step421-batch/PLAN.md) and the earlier [numeric design](../../research/step421-ln1/INTEGER-DESIGN.md). Release-mode negative-control hooks require the explicit `research-test-hooks` feature, intended only for research testing.
