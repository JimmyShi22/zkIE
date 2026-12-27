# Step 4.2.11 — real GPT-2 MLP output projection

The unique Gpt2Block entry now extends through Block0 mlp.c_proj:
LN1 → QKV → Score → Softmax → Attention×V → attention projection →
Residual → Rescale → LN2 → c_fc → GELU → c_proj.
The new public output is [T,768] Q26; no second residual is implemented.

The actual Model C/I/P/V, saved-proof verifier, independent integer reference,
T16/T512 basics and publication-budget check passed on the frozen source.
Workspace/build completion is recorded separately in VALIDATION.md.
The baseline is 9668636475b676a32739eccbbf12f7af5f43196c.
Measured source is 498aa8def38b65f45666d11568360f028dbd8cc4,
tree 9a309fb1e978012644caba41f177eecec9175e35.
A later documentation-only commit records this evidence; see source.sha256.

## Implementation and capacity
The real weight is [3072,768] Q12, bias is [768] Q12. GELU is Q14.
Y_int = X_int W_int + bias_int * 2^(26-12). No division or rounding is added.
The same configured Linear and Direct Claim path handles both MLP projections,
QKV and attention projection. No new model-specific arithmetic protocol or
Engine code was introduced. Core provides affine evaluation at a downstream
point, Graph GELU organizes it, and the existing Engine merge closes the
three downstream consumers per GELU feature chunk.

The original independent product-of-ranges LN contract made a naive downstream
bound exceed the centered field limit. MATH.md derives the tighter consequence
of the unchanged scheme-A sqrt/floor relations. It gives |LN output|<=1881728,
|c_fc|<=1378585286400 and |GELU|<=1346373000.
The exact authenticated c_proj weights then yield output absolute bound
3441523364982656, with centered-field margin 9219930511342309504.
The same bound applies at T16/T64/T512. It is not a sample maximum.
Host bound calculations and accumulation use checked i128.
LayerNorm arithmetic, its full constraints and all output integers are unchanged.

T512 initially failed Commit with "linear backend shape" on intermediate
921e170: a fixed 20-variable backend could not fit 512×4096.
The final generic Linear shape method derives required capacity, and the
component chooses max(existing capacity, native requirement). T64 remains
20 variables; this T512 instance uses 21. The failure log is retained.
No precision reduction or relaxed bound was used.

## Final measured result
Same machine and real weights/input, 60 valid tokens/T64, 12 heads,
EXP Q14, probability Q15, GELU Q12 grid/Q14 output, c_proj Q26;
Release, affinity 0–15, PCS16 only, research32/PoW10 unchanged.

| Metric | GELU baseline | With c_proj |
| --- | ---: | ---: |
| Commit seconds | 0.835737734 | 1.178497644 |
| Inference seconds | 1.234976820 | 2.310311506 |
| Prove seconds | 42.679151859 | 43.093944319 |
| Verify seconds | 1.306474600 | 1.318745794 |
| Static Commitment | 28 | 34 |
| Proof dynamic Commitment | 534 | 534 |
| Opening | 853 | 859 |
| Range Proof | 128 | 128 |
| Claim Merge | 483 | 486 |
| Proof bytes | 19954551 | 20079851 |
| Normal process HWM KiB, before controls | 1012572 | 1228884 |
| Whole test HWM KiB, including controls | 1543192 | 2256796 |

The new Linear's C/I/P/V is
0.333332224 / 0.989025526 / 0.481620662 / 0.006228061 seconds.
Whole Prove delta is +0.414792460 seconds. These are single-run comparisons,
not a statistically established speedup or stable regression estimate.
Normal HWM increased 216312 KiB; negative-inclusive HWM increased 713604 KiB.
These are process high-water marks, not an allocation-level causal profile.
Whole-test CPU utilization was 490.38%; it includes negative controls and
verifier initialization, not only Prove.

New static PCS: three native weight chunks and three bias chunks.
New dynamic PCS: zero. New Openings: three weights plus three biases.
New Range Proof: zero; new matrix Sumchecks: three.
Three GELU source-chunk claim merges are added without committing GELU outputs.
There are no independent Linear accumulator/output or bias-broadcast roots.
GELU proof cost is 15.999568981s / 0.346093867s, with its existing half-table,
RNE sign-bit sharing, range and lookup structure preserved.
Detailed actual scopes and events are in pcs-and-relation-scopes.csv.
Scopes are nested; do not sum inclusive protocol times/counts as disjoint costs.
Verifier initialization reauthenticates static projection parameters separately
from the reported Verify timing.

## Integer and FP32 comparison
All 49152 final integers, including 3072 padded elements, match the independent
NumPy integer reference. All 196608 GELU integers match the prior baseline.
The reference uses cached official checkpoint parameters and the prior GELU
integer tensor; it does not call Rust Compute. Its complete partial-sum capacity
is checked before using i64 matrix multiplication.

The native capture is the same recorded forward run, first 60 tokens, with
mlp.c_proj input/output available. 46080 valid final elements are measured.
Float64 reconstructions are offline references, not native kernels.

| Absolute error | max | mean | P99 | P99.9 |
| --- | ---: | ---: | ---: | ---: |
| End-to-end Q26 vs native FP32 | .060794190 | .002438784 | .009919168 | .040860571 |
| Propagated upstream, (G_int−G_native)W_fp32 | .061286615 | .002315982 | .009669861 | .039705188 |
| New projection quantization, Y_int−(G_int W_fp32+b_fp32) | .004524772 | .000734174 | .002429705 | .003360542 |

Weight-only, bias-only and native-FP32 arithmetic residual references are
separately recorded in numerics.json. Statistics are not subtracted from one
another. These errors characterize this capture, not a global FP32 equivalence
guarantee or application quality threshold.

## Identity, evidence and limitations
The new output stage and tightened inferred contracts intentionally change
ProofDAGId to 606d7403d75cd573d020e919d43c50a2e77c28686d049fa9b4200ed6948a0d45.
Publication encoding is v8-mlp-output; proof encoding is v20-mlp-output.
The prior GELU-only proof is not a proof of this extended model and is not
claimed compatible. Upstream integer values remain unchanged, verified above.

T16 runs L16 with captured inputs. T512 runs L65 with 60 captured inputs and
five valid zero rows, then padding; construction, Commit, Inference, prefix
equality and zero padding passed. No full T16/T512 proof or native 512-token
quality claim is made. No second residual or later operator is included.

Raw proofs, publication, input/reference fixtures, binary and logs remain in
authorized evidence storage; public manifests provide exact hashes and relative
artifact names. REPRODUCE.md gives commands. Earlier research and intermediate
failure evidence are preserved. The experiment retains research security
parameters and does not claim production deployment security.
