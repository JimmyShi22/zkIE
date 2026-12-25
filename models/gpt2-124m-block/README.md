# GPT-2 124M Block 0 LN1 and fused QKV experiment

This model covers the first LayerNorm and fused QKV projection of Block 0. It does not implement embeddings, attention scores, later operators, or a complete GPT-2 block. The Model interface performs Commit, deterministic integer Inference, Prove and Verify. Q8 and Q12 instance configurations are supported; other precision configurations are rejected.

`model::Gpt2LayerNorm` is the LN-only Model interface; its constructor accepts the token count and explicit instance configuration. The tensor operator uses three T x 256 feature tables and five internal graph proofs for all supported token counts; each row has shared A/B commitments. The same native 64-token capture supplies the 2/16/32/64-token experiments. A 512-token tensor shape is supported, but no real 512-token proof has been measured.

The verifier checks the integer calculation and its committed ranges. Native floating-point inputs and outputs are offline calibration and quality data, never execution witnesses. The proof configuration uses experimental security parameters; no FP32 bit-exactness or production-security claim is made.

See [tensor design and reproduction](../../research/step421-tensor/DESIGN.md), [measured results](../../research/step421-tensor/RESULTS.md), the [prior batch study](../../research/step421-batch/PLAN.md) and the earlier [numeric design](../../research/step421-ln1/INTEGER-DESIGN.md). Release-mode negative-control hooks require the explicit `research-test-hooks` feature, intended only for research testing.

The composed `model::qkv::Gpt2LnQkv` Model uses the real 64-token fixture and real fused projection weights and bias. Its Linear instance computes and proves Q12 integer projection, with the hidden tensor linked to the LN relation. The [QKV reproduction guide](../../research/step422-qkv/README.md) explains the external fixture and independent verification entry points.

The QKV model also accepts a Q24 output instance: the Q12 input and weight product retains its natural Q24 scale and the original Q12 bias is exactly scaled before commitment. The Q12 output instance remains available as the baseline. See the [delayed-requantization study](../../research/step4221-q24/RESULTS.md).

The Step 4.2.3 score model adds exact Q24 × Q24 tensor multiplication,
per-head range constraints and a Q51 interpretation of the unchanged raw
integer. See `docs/development/step423-score-plan.md` and
`research/step423-attention-score/DESIGN.md` for the supported domain,
proof composition and reproducibility.
