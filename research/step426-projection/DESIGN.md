# Output projection numerical and proof design

The model takes the real Block 0 `attn.c_proj.weight` [768,768] and bias
[768], quantized by RNE to Q12 and Q51. The previous Attention×V Context is
Q44 with layout [head,token,feature]. The proved exact Euclidean floor
conversion maps it to Q39, including negative values and its bounded remainder;
the layout-only head view gives [token,768]. The general Linear relation
multiplies Q39 by Q12 and adds Q51 bias, yielding Q51. Public padded output
rows are zero; for the internal linear relation they are reconstructed as the
static bias because their inputs are zero. No padded row enters a later valid
row. Bias is committed at its native feature dimension.

For T64, Softmax proves nonnegative P and valid-row sum <= 2^20+192; V has
the proved signed 28-bit Q24 range. Thus each Q44 Context integer has absolute
value <= (2^20+192)*2^27 = 140,763,258,159,104. For a floor divide by 32,
|q| <= 4,398,851,817,472. The actual Q12 weight matrix has maximum column sum
of absolute integers 1,494,954. Use each exact static column and its aligned
bias for the bound `|Y_k| <= |q|max * sum_j |W_jk| + |b_k|`; the maximum
is 6,576,731,853,854,605,312, below Goldilocks (p-1)/2 =
9,223,372,034,707,292,160. Both the static weight/bias digests and their PCS
commitments are bound to the DAG/publication; the fresh verifier authenticates
the commitments against the supplied static values. The signed public result
is explicitly checked against the bound. Each product and partial sum is
bounded by the same absolute-sum argument. The integer relation therefore does
not rely on sample extrema.

A directly retained Q56 bound from the same premises is
210,455,419,323,347,369,984, exceeding the centered field limit. The Q52 bound
with a four-bit shift also exceeds it. Q51 is the highest of these whole-bit
rescalings supported by the stated uniform Context and actual-column bounds in
a single signed field element; stronger proven per-feature bounds or a limb
representation could change that conclusion. The sample itself fitting is not
proof of global safety. T16 and T512 use their separately frozen tolerance and
bounds, listed in the capacity data. Assuming the existing signed-16 Q12 input
contract and exact alignment to Q51, the conservative future residual sum
bound is 6,594,746,252,364,087,296 at T64, also below the centered limit;
residual computation and its proof are not implemented here.

The rescale protocol commits quotient and remainder, proves their ranges and
returns a claim for the uncommitted numerator. Its point and value are routed
through the Attention×V relation, then the existing Softmax and V claims.
The quotient commitment is bound before downstream Linear challenges. Linear
input claims are mapped through head/feature chunks and opened against that
quotient commitment. No commitment or opening is made for the original Q44
Context or the concat view. The Linear protocol retains its existing output,
accumulator and static commitments; no claim is made that these are minimal.
The range/row-sum, causal mask, EXP, weight, request and transcript constraints
remain required. Precision, shape and exact static parameter digests participate
in the graph identity. See the report for tests, actual measurements and limits.

The Block caller explicitly supplies `ModelParameters.output_precision` for
this Node instance. The current supported setting is supplied by
`output_projection_q51()`; other numeric widths are rejected rather than
silently ignored. The quality budget is separately configurable and frozen.
The runtime component derives its Context bound from its bound upstream
Attention×V configuration and freezes effective precision, range and budget
into the graph and model publication identity.
