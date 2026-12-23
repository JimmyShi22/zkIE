# V2 workspace architecture

The dependency direction is model crates to Engine, Graph, and Core. Graph
owns node relations, claim execution, numeric propagation and reusable packed
builders; Engine owns the common deterministic Model contract and generic
execution. No GPT-2-specific branch is added to Engine.

- `crates/zkie-core`: field, transcript, PCS, sumcheck and reusable fixed-size indexed lookup, affine, range/bit decomposition, Boolean, pointwise product, dot product, vector projection and multipoint reduction protocols. Core takes a caller-owned opening boundary and has no Graph, Engine or model dependency.
- `crates/zkie-graph`: DataNodes, per-relation OpNodes, execution, claim
  routing, proof serialization, static numeric propagation and packed builders.
- `crates/zkie-engine`: `Model`, request-bound contexts, a generic scheduler boundary, sequential execution and read-only mapped storage. The mapping caller must guarantee the backing file stays immutable; the reduced generated-weight model does not yet load weights from files.
- `models/gpt2-block`: reduced deterministic block, explicit supported
  configuration, separate lifecycle implementation and integer reference.
- `models/poc-arithmetic`, `poc-attention`, `poc-two-query` and
  `poc-linear-lookup`: separate integer Model POCs.
- `models/poc-mul`: deterministic arithmetic entry and compatibility
  re-exports for historical examples and tests.
- `research/legacy-models`: historical native/Hint LegacyModel experiments;
  these are not the deterministic proof-mode Model interface.
- `research/step41-*`: preserved experiments, measurements and references.

`composable.rs` exposes Rust modules for individual operators and data nodes;
state, plan, execution and proof serialization still share a lexical scope.
This is not a general plugin ABI. Stable relation aliases and old research
module paths remain available. Graph owns operator-specific semantics, Claim
routing and its opening-audit adapter; Core protocols do not authenticate
Graph routing on their own. The small legacy POCs' opening-coverage audit is
not a substitute for the composable graph's per-claim closure mechanism.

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


The full block's owning crate now contains the complete tests and examples.
Historical `poc-mul` entry points are retained as compatibility forwards.
See [the Step 4.1.2 audit](../research/step412-architecture/PLAN.md) and its
implementation record for the actual boundaries and remaining limitations.

For a new deterministic Model, see [the V2 model guide](v13-adding-model.md).
