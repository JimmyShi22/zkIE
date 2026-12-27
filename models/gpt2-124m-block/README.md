# GPT-2 124M Block 0 experiments

The formal entry is `model::block::Gpt2Block`, configured by `config::parameters::ModelParameters`. Its internal real-input components cover Block 0 LN1, fused QKV, attention score, causal Softmax, Attention×V, head concatenation, output projection, the first residual addition, LayerNorm 2, the first MLP projection (c_fc), and gelu_new. They do not implement embeddings, the second MLP projection, later operators or a complete GPT-2 block. The entry implements Commit, deterministic integer Inference, Prove and Verify. LN-only Q8 and Q12 instance configurations are supported; unsupported configurations are rejected.

The internal LayerNorm component is accessible to standalone research tests via `model::component_test_support` when the `component-test-support` feature is enabled; its constructor accepts the token count and explicit instance configuration. The tensor operator uses three T x 256 feature tables and five internal graph proofs for all supported token counts; each row has shared A/B commitments. The same native 64-token capture supplies the 2/16/32/64-token experiments. A 512-token tensor shape is supported, but no real 512-token proof has been measured.

The verifier checks the integer calculation and its committed ranges. Native floating-point inputs and outputs are offline calibration and quality data, never execution witnesses. The proof configuration uses experimental security parameters; no FP32 bit-exactness or production-security claim is made.

See [tensor design and reproduction](../../research/step421-tensor/DESIGN.md), [measured results](../../research/step421-tensor/RESULTS.md), the [prior batch study](../../research/step421-batch/PLAN.md) and the earlier [numeric design](../../research/step421-ln1/INTEGER-DESIGN.md). Release-mode negative-control hooks require the explicit `research-test-hooks` feature, intended only for research testing.

The internal projection component uses the real 64-token fixture and real fused projection weights and bias. Its Linear instance computes and proves Q12 integer projection, with the hidden tensor linked to the LN relation. The [QKV reproduction guide](../../research/step422-qkv/README.md) explains the external fixture and independent verification entry points.

The QKV model also accepts a Q24 output instance: the Q12 input and weight product retains its natural Q24 scale and the original Q12 bias is exactly scaled before commitment. The Q12 output instance remains available as the baseline. See the [delayed-requantization study](../../research/step4221-q24/RESULTS.md).

The Step 4.2.3 score model adds exact Q24 × Q24 tensor multiplication,
per-head range constraints and a Q51 interpretation of the unchanged raw
integer. See `docs/development/step423-score-plan.md` and
`research/step423-attention-score/DESIGN.md` for the supported domain,
proof composition and reproducibility.

The internal causal Softmax component composes the fixed-capacity score relation with the reusable tensor-level causal Softmax. Scores remain Q51 until the single EXP-index rounding. The earlier Q10/Q12/Q14 index experiment used Q20 output; the current model configures output precision per instance. Inference selects a per-row approximate C; the proof checks the EXP and bounded normalization relations rather than the C search procedure. The input, static table, mask and instance configuration are bound by the model's ProofDAGId. See the [numerical design](../../research/step424-causal-softmax/DESIGN.md), [results and evidence](../../research/step424-causal-softmax/REPORT.md), and [stage plan](../../docs/development/step424-causal-softmax-plan.md). The proof attests the fixed integer relation; native FP32 and offline Attention×V are quality comparisons only.

Execution settings are independent of precision. `config::execution::ExecutionConfig` defaults to 16 PCS workers; choose `pcs_threads: 1` for serial operation. Build resources once with `resources()` and place them in `ModelParameters.resources` before constructing the Block or verifier. Model graph specifications are organized under `graph/` and each model lifecycle entry under `model/`.

The unified `model::block::Gpt2Block` selects one of capacities 16/64/512 by actual length. Each capacity has a separately approved commitment bound to the model definition and graph; a saved public publication can be checked by a separate verifier. The 60-row real-input full proof and bucket-specific coverage are recorded in the [v1.5 report](../../research/step4243-v15/REPORT.md); a full 512-capacity proof is not claimed.

Only `model::block::Gpt2Block` implements the formal Model lifecycle. Its `Input`, `Output`, `Statement`, `Commitments`, `Witness` and `Proof` are exported from the Block module. LN, QKV, score and Softmax are internal components; their standalone test adapters are in integration tests, not production Model implementations. The Block stores one request-bound engine context with per-component witness data. New operators extend this Block and its graph rather than introduce stage Models.

The current recommended probability output uses
`config::parameters::DEFAULT_PROBABILITY_BITS = 15`, the Q14 EXP input
table, Q24 V, Q39 Context and Q12 projection weights, producing Q51.
`ModelParameters` requires an explicitly supplied instance configuration;
other supported precisions remain configurable and must use their matching
table, bounds and Projection settings. There is no dynamic Context rescale
on this path. A/B Q20 configurations remain available where supported.

The residual output is the Q51 Projection plus the original Q12 Block input,
exactly aligned according to the frozen instance precisions. The same input
DataNode is used by LN1 and the residual; the verifier independently evaluates
the public request input for the residual claim and checks the LN input
binding. No residual-specific commitment, opening or range proof is created.
See the Step 4.2.7 report for bounds, test coverage and limitations.


LN2 uses its own Block 0 gamma, beta and frozen configuration. The Q51
residual is converted using nearest-even rounding to a constrained 19-bit Q12
input; outputs outside that range are rejected. LN2 uses a configured 48-bit
square-root radicand and 24-bit positive divisor; LN1 retains its previous
40/20-bit settings. The graph routes the residual through the independent conversion to LN2.
The three converted chunks are virtual: LayerNorm input claims and the
quotient-range claim reduce through Rescale to the Residual producer. Public
LN1 input claims are evaluated directly by the verifier. A/B, the Rescale
remainder, and necessary internal witnesses retain their commitments and
constraints. See the [final A report](../../research/step428-final/REPORT.md)
for actual counts and coverage; archived B/D/E experiments are not production
model paths.


The model graph shares helpers in `src/graph/builder.rs`; LayerNorm and QKV graph instances are organized in their respective graph modules. Internal LayerNorm proof routing is in `src/model/layer_norm/proof.rs`. The sole production Model entry remains `src/model/block.rs`.


The first MLP projection consumes virtual LN2 Q12 with real Q12 mlp.c_fc
weights and Q12 bias exactly aligned to Q24. ModelParameters.mlp_precision,
mlp_weights and mlp_bias configure it; the recommended precision is
config::precision::mlp_projection_q24(). The c_fc output is [T,3072] Q24 with zero padding; it is now internal to the Block. The same general Linear direct-claim implementation
handles QKV, attention output projection and c_fc. See the
[Step 4.2.9 report](../../research/step429-mlp-fc/REPORT.md) and
[reproduction](../../research/step429-mlp-fc/REPRODUCE.md).


GELU is an internal [T,3072] Q14 tensor. The checkpoint
uses gelu_new. ModelParameters.gelu_precision and gelu_table freeze signed Q24
to Q12 nearest-even conversion, an even correction table on [0,5], Q14 values and constrained
identity/zero tails. The table is static and native-sized, shared by all feature
chunks; each input claim reduces through the existing Linear direct-claim path.
Inference retains the GELU trace in the request witness context. The old fixed-Q8
GELU remains a historical reduced-model relation, not this model's activation.
See [Step 4.2.10](../../research/step4210-gelu/REPORT.md) for numerical bounds,
full-model evidence and limitations for that historical activation milestone.

The selected GELU Q12/Q14 instance uses the nonnegative correction table,
domain32768, with output integers unchanged. Its new relation/publication
identity is intentionally distinct from the signed-table baseline.


The MLP projection produces an internal Block0 mlp.c_proj [T,768] Q26 tensor. It consumes
GELU Q14, real Q12 weights [3072,768], and Q12 bias aligned exactly by
2^(26-12), with no Rescale. Configure mlp_output_precision,
mlp_output_weights and mlp_output_bias in ModelParameters.
Both MLP projections instantiate the same generic Linear and Direct Claim
implementation. Three c_proj output-chunk claims per GELU source chunk are
merged and reduced through GELU's affine output, without a GELU output,
Linear accumulator or Linear output commitment. Only native static
weights/bias add commitments. Invalid rows remain publicly zero; authenticated
static padding rows support the internal polynomial computation.

Scheme A's existing normalization relations give a tighter output contract
without changing its integers, rounding or proof constraints. The full bound
derivation, Q26 reference and measured acceptance are recorded in
[Step 4.2.11](../../research/step4211-mlp-output/REPORT.md).
This stage stops before the second residual addition.


## Complete single Block Q12 output

The public output is now [T,768] Q12. The unique first Residual Q51-to-Q12
conversion uses nearest-even rounding and shares its DataNode and stored
Witness between LN2 and the second residual skip. The MLP projection Q26
is converted by the same generic nearest-even relation to Q12; the two
Q12 tensors are added exactly. Both shifts are derived from instance precision.
The old signed-floor production baseline remains at commit
189feacca7f73a0acce6faadcaaf1d90ed212258 with its original reports and data.
No second production graph is maintained.

Both conversion outputs and the MLP projection remain virtual. Necessary
parity/remainder/range protocol witnesses remain committed; shared input
consumer claims are merged through Engine before returning to the producer.
Inference stores conversion witnesses for Prove reuse. Only PCS is parallel.
See [Step 4.2.12](../../research/step4212-second-residual/REPORT.md) for the
final measured acceptance scope, numerical migration and reproduction.
This is one Block only; no multilayer execution is implemented.

Step 4.2.14 keeps one `Gpt2Block` with flat local component ownership and explicit instance rounding. See [finalization report](../../research/step4214-block-finalization/REPORT.md) for validation and separate sampled/static I/O contracts.
