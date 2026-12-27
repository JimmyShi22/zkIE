# Step 4.2.16 research — candidate record

This follows the separately validated functional baselines in BASELINE.md.
No sampled extreme is used as a proof bound. Precision, mixed rounding,
security parameters, weights and requests are unchanged.

## Static range inference

Config::for_signed_mean derives a row-average contract from the authenticated
signed input interval and the fixed feature count. For N=768, LN1 uses a signed
26-bit sum and 16-bit quotient; LN2 uses a signed 29-bit sum and 19-bit quotient.
Euclidean floor preserves the input interval. The quotient/remainder equations
and all retained range checks remain in force. This replaces the former generic
44/24-bit mean configuration, not the mathematical mean.

For integer sqrt, the retained root range gives 0 <= S < 2^(b/2), b even and
b <= 60. The retained square product relation therefore determines
0 <= S2 < 2^b below the centered Goldilocks bound. Only the redundant S2 range
argument is removed. Radicand, root, low/high slack, affine and product checks
remain. The operator relation identifiers are versioned.

static_ranges.py uses authenticated LN interval derivation and pinned real
QKV weights. Even this tighter LN bound (1,881,728) yields conservative Q/K/V
column bounds exceeding their consumer intervals. Those range proofs remain.
Signed29 Q/K still does not imply the old +/-2^60 Score contract; both explicit
Score interval proofs introduced by the functional fix remain.

## Witness decomposition and lookup composition

The research example chunk_lookup_compare.rs compares the existing bit range
with complete conservative 8/16-bit indexed-lookup compositions.
Every candidate retains the current indexed LogUp API's independent legal-index
precondition, signed offset reconstruction and highest partial-chunk range.
This composes existing zkIE protocols, not imported protocol code.
It uses the frozen c_fc tensor's first 1024-feature chunk per token after
the existing half-offset Q24->Q12 conversion.

Initial single samples (Prove seconds, bit32 / chunk8 / chunk16):
T64: 0.769782 / 1.086596 / 1.090683.
T512: 5.989141 / 8.568150 / 7.511902.
Proof bytes: T64 95,915 / 804,907 / 565,999;
T512 608,160 / 1,463,624 / 1,184,576.
Table commitment is timed separately. These are local component results,
not full-model savings or a general claim that chunk lookup cannot improve.

No new chunk-lookup range path is selected. Existing GELU sign extraction from
the authenticated quotient Bit Tensor remains active. Remainder and quotient
retain their complete signed reconstruction constraints. The current lookup
composition does not supply a common decomposition replacing all requantization,
sign, clipping and index constraints. No unimplemented fused GELU/EXP relation
is claimed. Softmax's delta<=0 check cannot simply be inferred from a rounded
quotient<=0: small positive deltas can round to zero. It remains.

Reference inspected: Lagrange-Labs/deep-prove at
f79de4324971855517f98f1bad96be33ed87d058,
zkml/src/layers/requant/{mod,evaluate,lookup,prove,verify}.rs,
and zkml/src/iop/chunking.rs. Requant aligns its value-chunk layout to its
quantization BIT_LEN and combines lookup trace handling. Its graph chunking is
not the same as zkIE's range-bit packing. No source was copied or ported;
the custom LICENSE is retained in the local reference. zkIE's mixed
Floor/half-offset semantics remain unchanged.

## Native row domain

native_row_compare.rs measured the unchanged existing constant-divisor and
sqrt components over repeated T*256 versus native T domains. Two alternating
samples were saved. For T512 the mean prover was 1.721/1.712 s versus
0.03285/0.03266 s; sqrt 6.411/6.376 s versus 0.08924/0.08929 s.
These isolated figures exclude cross-domain closure and must not be added
to full-model timing as independent savings.

The selected integrated implementation keeps one Tensor LayerNorm. MeanRows
and ScaleRows use the native row backend. Each feature chunk's square-sum
relation stays in the feature domain, and its result is consumed by ScaleRows.
Mean claims map to the original tensor at 1/2 on each reduced feature axis,
with value divided by 256. Square-sum claims select the zero feature coordinate
of the fully reduced/repeated SumBit output, then route through the square
and original X/A relations. Every returned X claim closes through the parent
model; A/B remain native authenticated auxiliaries.

There are three additional internal square-sum plans, independent of token
count, but no new committed row-statistic tensor. Core row-sum mapping,
existing Graph plans and the Engine scheduler are reused; Engine is unchanged.
T16 retains the feature-domain path because 16 native row lanes are below the
PCS minimum of 32. T64/T512 use 64/512 row lanes. Compute currently materializes
full square-sum prefix tables; this limitation is explicit. Row arithmetic
and protocol witnesses use the native domain.

Identity changes: Block proof format v26, model definition v13, new internal
row schedule and configured numerical DAG. Old proofs are archived;
cross-version proof acceptance is not claimed. Integer output equivalence
is checked separately.

## Validation status at candidate freeze

Core mean endpoint tests and Graph sqrt boundary/product-binding tests passed.
Native-row public-input closure/request/output controls passed for T64/T512.
Real L500/T512 Commit/Inference matched all 393,216 frozen output integers.
The log named research-model-ci64 actually ran env512-range.sh (L500/T512);
the executed environment and printed count determine its scope.
Final model proofs, replay and Workspace acceptance will be recorded after
completion; local checks are not final acceptance.

Directory review: the generic interval helper belongs to Core; row relation
assembly and claim mapping belong to the existing Graph LayerNorm directory;
Models select configurations and describe bound/shape metadata.
Research examples require research-test-hooks and are not production exports.
No new Engine dispatch, model, remote branch or parallel strategy is added.

## Final acceptance

Both final full-model proofs and independent saved-proof verification passed at 6ebdf274. Workspace completed 332 passed / 0 failed / 53 ignored, with Release targets and fmt passing. See REPORT.md and TESTS.md for complete measured outcomes and explicit limits; the candidate-freeze status above is historical.
