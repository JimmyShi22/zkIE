# V2 workspace architecture

The dependency direction is model crates to Engine, Graph, and Core. Graph
owns node relations, claim execution, numeric propagation and reusable packed
builders; Engine owns the common deterministic Model contract and generic
execution. No GPT-2-specific branch is added to Engine.

- `crates/zkie-core`: underlying field, transcript, proof primitives and the fixed-size indexed lookup protocol. Graph supplies its authenticated opening adapter.
- `crates/zkie-graph`: DataNodes, per-relation OpNodes, execution, claim
  routing, proof serialization, static numeric propagation and packed builders.
- `crates/zkie-engine`: `Model`, request-bound contexts, generic execution and read-only mapped storage. The mapping caller must guarantee the backing file stays immutable; the reduced generated-weight model does not yet load weights from files.
- `models/gpt2-block`: reduced deterministic block, explicit supported
  configuration, separate lifecycle implementation and integer reference.
- `models/poc-arithmetic`, `poc-attention`, `poc-two-query` and
  `poc-linear-lookup`: separate integer Model POCs.
- `models/poc-mul`: deterministic arithmetic entry and compatibility
  re-exports for historical examples and tests.
- `research/legacy-models`: historical native/Hint LegacyModel experiments;
  these are not the deterministic proof-mode Model interface.
- `research/step41-*`: preserved experiments, measurements and references.

`composable.rs` includes narrowly separated source files in a shared Rust
module. This preserves existing private proof types and the exact wire encoding;
it is not a claim that the research backend has a general plugin ABI. Stable
relation aliases are provided while old research module paths continue to work.

The current full block accepts only sequence length 3, hidden width 4, two
heads, MLP width 16, 256 lanes and Q8. Unsupported settings are rejected.
Packed LayerNorm and Softmax builders accept an axis width; their callers must
bind compatible dimensions, counts and masks. Alternate widths have numerical
unit coverage, not full-model proof acceptance. Static propagated bounds remain
conditional on each relation's enforced domain. The 32-bit backend parameters
and fixed shape are experimental; no native FP32 equivalence or production
security is claimed.

The old Step 4.1 commands remain available through compatibility exports;
`cargo test --workspace --offline --locked` runs workspace tests. The saved
proof verifier takes an externally approved graph identity and does not rerun
inference. See the individual research reports for evidence and limitations.
