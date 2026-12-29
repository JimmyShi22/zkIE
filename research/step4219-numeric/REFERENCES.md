# Public reference provenance

Read-only reference commit: `f79de4324971855517f98f1bad96be33ed87d058`.

- [GPT2 quantization](https://github.com/Lagrange-Labs/deep-prove/blob/f79de4324971855517f98f1bad96be33ed87d058/zkml/src/quantization/llm_quant/gpt2.rs): `GPT2RMSNorm.apply` precedes embedding/projection rotations; QKV and attention output also have head-coordinate transforms. These are graph-wide parameter changes, not a drop-in hidden-state rounding rule.
- [Rotation](https://github.com/Lagrange-Labs/deep-prove/blob/f79de4324971855517f98f1bad96be33ed87d058/zkml/src/quantization/llm_quant/rotation.rs): normalized block Hadamards and permutation, with two block transforms for non-power-of-two residual widths such as768. Normalization is1/block_size for the two-transform construction. It retains the native dimensions; it does not pad to1024 and truncate.
- [GPT2 LayerNorm adaptation](https://github.com/Lagrange-Labs/deep-prove/blob/f79de4324971855517f98f1bad96be33ed87d058/zkml/src/model/transform/impls/gpt2rmsnorm.rs): centers embedding/position and residual-producer matrices/bias, replaces LN by RMSNorm, absorbs gamma/beta into following linear. The final projection changes its storage key because its weight no longer equals the initial embedding matrix. Its numerical tests use tolerance; they are not an integer-equivalence theorem for zkIE Scheme A.
- [License](https://github.com/Lagrange-Labs/deep-prove/blob/f79de4324971855517f98f1bad96be33ed87d058/LICENSE) and [README](https://github.com/Lagrange-Labs/deep-prove/blob/f79de4324971855517f98f1bad96be33ed87d058/README.md): README directs to the custom Lagrange license despite permissive Cargo metadata. This task uses public design facts only; no source copied, translated, vendored or dependency added. This is a provenance decision, not a legal opinion.

Our Q3⊗H256 transform, tests and integer-basis experiment are independently
implemented from standard matrix identities and existing zkIE numerical kernels.
They are not claimed to reproduce DeepProve's quantized outputs or transform.
