# Real GPT-2 124M single Block

`model::block::Gpt2Block` is the only production `Model` entry. It implements
Commit, deterministic integer Inference, Prove and Verify for one real GPT-2
Block: LN1 → QKV → Attention Score → causal Softmax → Attention×V → head view →
attention projection → Residual1 → Rescale → LN2 → c_fc → gelu_new → c_proj →
Rescale → Residual2. Input and public output are Q12 `[T,768]`; invalid rows
are zero. Full-model embedding, twelve-layer inference and tied LM Head are
separate offline research, not production multi-Block proofs.

## Configuration and ownership

`config::parameters::ModelParameters` owns weights and frozen instance numeric
settings. Each actual length selects an independently constructed/approved
bucket 16, 64 or 512; the verifier checks the corresponding publication.
`graph/` connects instances and their native DataNode shapes. `model/` composes
components and the Block lifecycle; mathematical tensor operators belong to
Graph, reusable proof relations to Core, and request/PCS resources to Engine.

The Block module exports `Input`, `Output`, `Statement`, `Commitments`, `Witness`
and `Proof`. Its private modules separate construction, lifecycle and archive
responsibilities; moving source files does not change protocol labels or v39
proof encoding. LN1/LN2 reuse Tensor LayerNorm Scheme A, projections reuse
Linear, and the two residuals and conversions reuse their generic operators.

The current instance uses Q14 EXP input, Q15 probabilities, Q24 V, Q39 Context,
Q12 projection weights, Q51 Residual1, Q24 c_fc, Q14 GELU and Q26 c_proj.
External downscales use half-offset Floor (ties toward positive infinity);
LayerNorm normalization/affine and its mathematical mean/root/division retain
Floor. These rules are instance configuration, not a global rounding override.
The earlier RNE experiments remain reproducible at their recorded commits.

Inference retains witnesses for Prove. Produced tensors use the existing
virtual claim routes; necessary auxiliary witnesses and authenticated static
weights/tables remain bound. PCS execution resources are shared and configurable
(default 64 workers); other computation and graph scheduling remain serial.
The experimental WHIR security target is not a claim about whole-system security.

## Tests and saved-proof replay

Regular tests use `cargo test --locked --offline -p zkie-gpt2-124m-block`.
The explicit `component-test-support` feature exposes only standalone component
adapters; `research-test-hooks` enables archival/statistical and negative-control
helpers. Neither creates a second production Model or default research path.

With the approved external fixture environment and exclusive resources:

```sh
cargo test --release --locked --offline -p zkie-gpt2-124m-block --all-features \
  --test full_block_model full_block::lifecycle::real_independent_bucket_model \
  -- --exact --ignored --nocapture
cargo test --release --locked --offline -p zkie-gpt2-124m-block --all-features \
  --test full_block_model full_block::replay::independent_bucket_saved_proof_verifier \
  -- --exact --ignored --nocapture
```

Length and bucket come from the fixture configuration, not the test name.
`legacy_softmax_model` retains the earlier component regressions; the new full
Block tests separate fixture, lifecycle, replay and contract cases. See the
[entry-point map](../../research/step4219-architecture-numeric/REPRODUCE.md).

The [v39 report](../../research/step421711-metadata/REPORT.md) records real
L500/T512 acceptance and archive compatibility. The [numeric census](../../research/step4218-numeric-census/REPORT.md)
separates observed full-model widths from authenticated single-Block contracts.
The [research index](../../research/README.md) preserves earlier milestones,
source pins and their narrower historical coverage. Reduced `gpt2-block` and
`poc-arithmetic` crates remain focused regression models, not alternate real
GPT-2 entry points. Engineering regressions do not replace the pending human
binding review.
