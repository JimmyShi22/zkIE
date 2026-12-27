# Step 4.2.9 — real GPT-2 first MLP projection

## Scope and source

The sole Gpt2Block entry now extends the selected LayerNorm A path through
Block 0 mlp.c_fc. No GELU, second MLP projection, new proof protocol, or
security-parameter change is included. Baseline:
ee38621d2408562a5be1fe54eede43f568fdc298.

Tested executable source: 83d68363485245a5aa4148584a1e924bbb96d13b.
Source tree: 42a7359503e465d5b342d97c64f2c2c6710b8b0d. Later delivery changes are documentation and
evidence only; the source manifest records the comparison.

Full real model, independent saved-proof verification, integer reference and
T16/T512 basic checks passed. Workspace/Release/fmt completion is recorded in
[validation](VALIDATION.md); do not infer those results from the model run.

## Computation, bounds and frozen configuration

LN2 output X is Q12, W is the real 768×3072 Q12 h.0.mlp.c_fc.weight,
and the 3072-element real bias is initially Q12. With frozen LinearPrecision,
the model derives the exact bias multiplier from output_fraction_bits minus
bias_fraction_bits. The current result is Y_int = X_int W_int + b_int ×4096,
Q24, without division or rounding.

Linear::new_with_static_parameters derives column-specific accumulator and
output bounds from the enforced upstream LN2 output contract and exact
authenticated weights. Numerical samples do not determine these bounds.

| Quantity | Guaranteed integer bound |
| --- | ---: |
| LN2 absolute output contract | 17,179,899,920 |
| Maximum absolute Q12 weight | 18,791 |
| Maximum column weight L1 | 732,614 |
| Individual product absolute bound | 322,827,499,396,720 |
| Partial accumulator absolute bound | 12,586,235,199,990,880 |
| Maximum aligned bias absolute value | 12,517,376 |
| Maximum column output absolute bound | 12,586,235,205,000,288 |
| Goldilocks centered limit | 9,223,372,034,707,292,160 |
| Output capacity margin | 9,210,785,799,502,291,872 |

For every column k, each partial sum is bounded by B_X Σ_j |W_jk|, and
the final biased value by that sum plus |b_k ×4096|. The host calculation uses
the existing Linear widened integer arithmetic. Bounds are below the centered
field limit and i64 limit. Bias alignment is checked in i128 before conversion.
Token count is not a reduction axis, so these bounds hold for T16/T64/T512.
Unsupported scale alignments, precision mismatches, malformed shapes and
capacity failures return errors. Upstream range constraints remain intact.

## Reuse, native shapes and claim routing

No Core or Engine protocol changes were necessary. The existing general Linear
implementation supports rectangular 768→3072. The model adds configured graph
wiring and an internal component, not another Model or proof relation.
Shared static Linear commitment storage is in model/linear.rs; graph/linear.rs
wires the existing OpNode. Model builder Softmax-specific error labels were
changed to generic graph labels.

The public output supplies three native evaluation claims. Each Linear direct
proof opens its authenticated weight/bias block and reduces to the three LN2
feature-block claims. LN2 merges the three consumers per feature block and
reduces through its existing relations, independent Rescale, residual and
upstream Block. No LN2-output, accumulator, c_fc-output or broadcast-bias
dynamic commitment is added. Inference retains the LN2 trace; c_fc Prove
consumes it without repeating the matrix multiplication.

| Tensor | Native layout and PCS treatment |
| --- | --- |
| LN2 output | Three T×256 blocks, Virtual; 12/14/17 variables for T16/64/512 |
| c_fc weight | Three 1024×1024 blocks, 20 variables; 768 real input rows plus own power-of-two padding |
| c_fc bias | Three 1024-element blocks, 10 variables; no Token broadcast commitment |
| c_fc output | Three T×1024 blocks, Virtual/public evaluation; 14/16/19 variables |
| Accumulator | No independent commitment or opening |

Public padded outputs are exactly zero. The internal polynomial of LN2 on a
zero padded residual evaluates to its authenticated beta. Therefore the internal
c_fc padded row is the fixed static value LN2_beta W + aligned_bias.
The verifier reconstructs only that static padding row when evaluating the
output polynomial. All valid rows are proved by the Linear relation.
This preserves LN2 integer semantics; valid-row proofs are not replaced by
verifier inference.

Definition, DAG, request binding and publication include c_fc configuration and
static parameters. Publication encoding is v5-mlp-fc and proof encoding is
v17-mlp-fc; an LN2-only proof is not a proof of the extended model.
Current DAG: c3461599f025174eb93485ef9538953fb975540106abfd391062fa4934c367ff. The saved new proof passed separate-process verification.

## Real-model measurements

Same real pretrained GPT-2 124M Block 0 capture, 60 valid Tokens/T64,
12 heads, Q14 EXP, Q15 probability, Q24 V, Q39 Context, Q51 residual,
LayerNorm A Q12, c_fc Q24. Release, affinity 0–15, 16 PCS workers; other
computation serial. Research security 32-bit/10-bit PoW unchanged.
These are single runs, not a statistical speedup claim.

| Metric | Step 4.2.8.3 baseline | This source |
| --- | ---: | ---: |
| Commit, seconds | 0.487292 | 0.842276 |
| Inference, seconds | 0.341778 | 1.226571 |
| Prove, seconds | 26.853256 | 27.097079 |
| Verify, seconds | 1.013706 | 0.957853 |
| Static Commit phase PCS commitments | 21 | 27 |
| Prove phase PCS commitments | 387 | 387 |
| Prove/Verify openings | 607 | 613 |
| Range proofs | 98 | 98 |
| Claim merges | 384 | 387 |
| Proof bytes | 13,426,896 | 13,557,218 |
| Full test-process peak RSS, KiB | 851,512 | 1,388,396 |

c_fc itself: Commit 0.339571s, Inference 0.844580s, Prove 0.488050s,
Verify 0.007958s. Its scope records 6 static commitments (3 weights + 3 bias),
zero dynamic commitments, 6 openings, 3 product Sumchecks and no Range proof.
Three additional LN2 consumer merges are counted under the existing LN2 path.
PCS work inside c_fc: static commitment 0.301594s, opening 0.436291s,
opening verification 0.005143s. These nested times must not be added to
component totals. Overall proof time increased 0.244s in this comparison;
c_fc time differs from that whole-run difference.

Publication loading performs no recommit. Verifier initialization authenticates
8 static projection roots: 2 prior output-projection roots and 6 c_fc roots.
Initialization is separate from the Verify timer. Verify retains 12 existing LN
static commitment calls. Full counts/domains are in [results.json](results.json);
nested timings are not independent costs.

## FP32 comparison and integer reference

The original same-run capture includes layer0.mlp.c_fc.input and .output.
The first 60 rows of the 64-token causal capture are used. These are native
captures, not reconstructed results. Python independently quantizes the actual
weights/bias nearest-even Q12 and computes all 184,320 valid outputs with
arbitrary-precision integers. All 196,608 public entries, including 12,288
padding zeros, match Rust exactly.

| Error comparison | Maximum absolute | Mean absolute | P99 | P99.9 |
| --- | ---: | ---: | ---: | ---: |
| Full integer result vs native c_fc | 0.012791097 | 0.001290672 | 0.004733793 | 0.006558711 |
| Upstream LN2 error propagated with original W | 0.013405345 | 0.001260563 | 0.004653434 | 0.006529172 |
| c_fc quantization at identical integer LN2 input | 0.001539991 | 0.000246565 | 0.000805249 | 0.001031763 |
| Weight quantization alone, same input/original bias | 0.001567190 | 0.000240069 | 0.000784282 | 0.001008907 |
| Bias quantization alone | 0.000122063 | 0.000061301 | 0.000121273 | 0.000122026 |
| Native kernel vs FP64 original-input matmul | 0.000002684 | 0.000000177 | 0.000000857 | 0.000001412 |

Each row comes from its own signed difference array. Error summaries are not
subtracted or added for attribution. Integer MAC rounding error is zero.
FP32 differences are sample quality measurements, not global approximation
guarantees or FP32 bit equivalence.

## Memory investigation

The previous +61,364 KiB between structural-refactor runs cannot be attributed
from two old process maxima alone: no allocation-site profile was saved.
Inspection confirms static opening data use shared ownership, public
commitments omit prover data, and vector clones remain in model configuration
and negative-test setup. Evidence is insufficient to call the old increase a
leak or assign it to a specific function.

New HWM observations: after Commit 457,832 KiB; after Prove 893,240 KiB;
after Verify/before negative controls 923,380 KiB; after controls 1,388,396 KiB.
Thus 465,016 KiB of the current high-water increase occurs during controls,
which construct additional verifiers and cloned parameter sets. This does not
retrospectively explain the old +60 MiB. A c_fc weight/bias i64 parameter copy
is 18,898,944 bytes; the Block owns frozen parameters and a Linear component,
and tests retain prover/verifier/negative variants. No unmeasured allocation
optimization is claimed. Whole-test RSS includes controls in both comparisons.

## Evidence and limits

See [VALIDATION.md](VALIDATION.md), [numeric-results.json](numeric-results.json),
[artifact-manifest.json](artifact-manifest.json) and sanitized [logs](evidence).
Raw logs, fixtures, proof/publication and failed intermediate records remain
in the authorized archive. Relative artifact names and hashes expose no machine
access details. T512 covers construction, Commit and Inference/padding checks,
not a full proof. Quality data is one captured sample, not a multi-seed study.
An intermediate independent test failed a stale static commitment count
(2 versus 8); final independent verification passes. A memory-log scope
compilation error was corrected before this tested source.
No GELU or subsequent MLP operator is implemented.
