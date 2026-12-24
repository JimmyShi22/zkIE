# GPT-2 124M Block 0 LN1 experiment

This model covers only the first LayerNorm of Block 0, for two tokens and all 768 features. It does not implement embeddings, attention, later operators, or a complete GPT-2 block. The Model interface performs Commit, deterministic integer Inference, Prove and Verify. The current verifier-approved configuration is Q8; other configurations are rejected.

The model accepts quantized pretrained gamma/beta and two quantized native hidden-state rows. It packs 128 features from each row into each of six 256-lane chunks. Its mean and scale checks and six output graphs share authenticated input commitments and four per-row dynamic A/B commitments. Verifier-checked range proofs bind the input and shared values. The aggregate identity binds all graph identities, static commitments, node configurations and bounds.

See [the numeric design](../../research/step421-ln1/INTEGER-DESIGN.md), data provenance and experimental results in that directory. Native float values are offline comparison data, never formal witnesses. This is research with experimental proof parameters; no FP32 bit-exact or production-security claim is made.
