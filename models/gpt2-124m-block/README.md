# GPT-2 124M Block 0 LN1 experiment

This model covers only the first LayerNorm of Block 0 and all 768 features. It does not implement embeddings, attention, later operators, or a complete GPT-2 block. The Model interface performs Commit, deterministic integer Inference, Prove and Verify. Q8 and Q12 instance configurations are supported; other precision configurations are rejected.

`model::Gpt2LayerNorm` is the single Model interface; its constructor accepts the token count and explicit instance configuration. The tensor operator uses three T x 256 feature tables and five internal graph proofs for all supported token counts; each row has shared A/B commitments. The same native 64-token capture supplies the 2/16/32/64-token experiments. A 512-token tensor shape is supported, but no real 512-token proof has been measured.

The verifier checks the integer calculation and its committed ranges. Native floating-point inputs and outputs are offline calibration and quality data, never execution witnesses. The proof configuration uses experimental security parameters; no FP32 bit-exactness or production-security claim is made.

See [tensor design and reproduction](../../research/step421-tensor/DESIGN.md), [measured results](../../research/step421-tensor/RESULTS.md), the [prior batch study](../../research/step421-batch/PLAN.md) and the earlier [numeric design](../../research/step421-ln1/INTEGER-DESIGN.md). Release-mode negative-control hooks require the explicit `research-test-hooks` feature, intended only for research testing.
