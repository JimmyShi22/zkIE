# Preliminary statistical relation and numerical bounds

This is a conservative mathematical checkpoint, not an implemented or
verified proof. E has not passed an error-budget review or model acceptance.
The runnable `bounds.py` uses exact integer and rational arithmetic to check the
constants below; displayed decimals are rounded for readability.

## Definitions and admitted range

For one row, let n=768, epsilon=1/100000, Delta=2^-12, x be the decoded
integer input, m=mean(x), s^2=mean((x-m)^2), and y=(x-m)/sqrt(s^2+epsilon).
Let a and b be decoded A and B, b>0, q=(x-a)b, and l=Delta*floor(q/Delta).
Thus e=l-q satisfies -Delta<e<=0, including for negative q. The prior
instance contracts admit LN1 x in [-8,8) Q12 and LN2 x in [-64,64) Q51;
B is Q12 and bounded by 1,295,268 integer units, hence b<317. The integer
multiplication/remainder relation and those ranges must actually be proved and
bound to the same row and request. Merely computing them is insufficient.

For D-compatible Compute, a=floor(m*2^Fx)/2^Fx and
b=Delta*floor((1/sqrt(s^2+epsilon))/Delta). For all admitted inputs b>0:
sqrt(s^2+epsilon)<64.005 for LN2 and <8.005 for LN1. Popoviciu gives
s <= half the admitted input range. Bound b*mean-floor error by
v=317*2^-Fx and reciprocal floor relative error by
t=(M+1/200)*Delta, where M=8 or 64. E may accept additional witnesses;
its verifier need not prove these generation steps, but the completeness
calculation applies specifically to the deterministic witness just described.

## Completeness: fixed sufficient tolerances

Writing d=b(m-a), |d|<v and mean(q)=d. Since the floor residual has
magnitude <Delta, `|sum(l)| < n*(v+Delta)`.

Since b<=1/sqrt(s^2+epsilon) and its shortfall is <Delta,
`1-2t < b^2*(s^2+epsilon) <= 1`. Also
`mean(q^2)+epsilon*b^2 = b^2*(s^2+epsilon)+d^2` and
`sqrt(mean(q^2)) <= 1+v`. Therefore

```
|mean(l^2)+epsilon*b^2-1|
  < tau = 2t + v^2 + 2*Delta*(1+v) + Delta^2.
```

These are safe upper bounds, not tight or recommended application budgets.
Choose integer thresholds by outward ceiling before committing the model;
never derive them from the current row. `bounds.py` gives the conservative
mean-sum bounds 59.625 (LN1) and just above 0.1875 (LN2), and tau values
about 0.010425 and 0.031741 respectively. They are not both attained
simultaneously in general. In particular, the suggested RNE half-grid bound
is not complete for the existing floor semantics: the exact Q12 row of 767
ones and one zero has A=0, B=1295263, and integer sum(L)=242372, whereas
n/2=384. No floating-point computation is needed for this counterexample.

## Arbitrary accepted witnesses

Suppose a verifier enforces both `|sum(l)|<=n*alpha` and
`|mean(l^2)+epsilon*b^2-1|<=tau`, together with the exact floor-product and
all range, binding and no-wrap conditions. Put h=alpha+Delta. Since
mean(q)=b(m-a), `|b(m-a)|<=h`. From |l-q|<Delta, nonnegative epsilon*b^2,
and the upper square-sum bound,

```
|b^2*(s^2+epsilon)-1| <= rho
rho = tau + 2*Delta*(1+tau) + Delta^2 + h^2.
```

This uses sqrt(1+tau)<=1+tau. If 0<=rho<1, then
`|b*sqrt(s^2+epsilon)-1|<=rho/(2-rho)`. Also
`|x_i-m|/sqrt(s^2+epsilon)<=sqrt(n-1)<28`. Consequently every accepted
witness obeys

```
|l_i-y_i| < Delta + h + 28*rho/(2-rho).
```

For alpha=v+Delta and tau above this conservative normalized-output bound is
0.317928 for LN1 and 0.459558 for LN2. They are bounds relative to real
LayerNorm on the *same quantized input*, not FP32 end-to-end measurements,
not tight maxima, and not a decision that the application budget is adequate.
Alternative fixed ranges, rounding or tighter analysis may give smaller bounds.
For affine output, with quantized gamma g and beta c and floor affine output,
`|output-(gamma*y+beta)| < |g|*bound + 28*|g-gamma| + |c-beta| + Delta`.
This conditional formula does not assign an unverified real-weight rounding
error. Upstream input quantization and propagation require a separate bound.
The existing candidate Port budget is marked `worst_case=false`; this study
has not established an approved quantitative worst-case target.

## Integer encoding and unresolved verification work

With FB=FL=12 and epsilon=1/100000, the normalized square condition has the
exact unscaled integer numerator

```
S = 100000*sum(L_int^2) + n*B_int^2 - 100000*n*2^24.
```

An outward-rounded bound on |S| expresses tau without approximating epsilon.
The signed-18-bit L and B<=1295268 ranges imply the sum of the two positive
terms is at most 1,320,702,441,670,520,832, below the centered Goldilocks
limit 9,223,372,034,707,292,160, per row, independently of T16/T64/T512.
This does not by itself establish field no-wrap for every intermediate,
partial sum, difference, multiplication, padding rule, or encoding. Those
conditions, the signed row-sum bound, exact thresholds, A/B challenge binding,
product limbs, and full claim routing must be explicitly enforced.

The bound above is sufficient, not a proof that a proposed implementation
implements the constraints. No E relation, E model proof, independent process
verification, E performance measurement, or final acceptance has run yet.

## Necessary global thresholds admit a >0.2 LN2 deviation

`uniform_thresholds.py` checks a stronger limitation using exact rationals.
For the signed-58-bit Q51 input contract, a canonical floor witness on a row
with 384 entries of -(2^57-1) and 384 of +(2^57-1) requires fixed absolute
thresholds at least 0.000122070312 in the per-element mean and
0.031246153135 in the per-element corrected second moment. Thus these minima
are not consequences of the conservative upper bounds above.

For another admitted row with 767 zeros and one value 63, A is the canonical
floor mean and the canonical integer B is 1802. Choosing instead B=1776 and
generating L using the same exact signed-floor product gives mean error
0.000076293945 and corrected second-moment error 0.029666793838. Both satisfy
*any* pair of global symmetric absolute tolerances that accepts the first
canonical row. A, B, L, and all remainders satisfy their stated ranges and
per-element integer product relation. The last normalized output is
111742/4096 < 27.3 while the same-input ideal result is >27.5, the latter
certified by rational squaring. Thus this particular fixed-threshold relation
cannot guarantee a normalized per-element error below 0.2 over the whole
existing LN2 input domain. This does not rule out a different fully constrained
relation, a narrower certified input domain, a higher reciprocal precision, or
an explicitly approved error budget exceeding 0.2. Nor is it a result about
actual GPT-2 sample accuracy, protocol failure, or the affine output.

The exact example in `ln1_floor_gap.py` also shows a separate completeness
cost of retaining the existing LN1 floor-mean Compute. For the 767-one,
one-zero Q12 row, the canonical normalized result for a one entry is
316/4096, while its ideal same-input LayerNorm value is below 0.001. Thus
the existing deterministic witness itself differs from ideal by more than
0.07 at that coordinate. This follows from the retained floor mean; it is not
an arbitrary-witness argument and does not establish errors on real samples.

Both examples concern the entire declared per-node input contract. Their
reachability through the full upstream model has not been established. A
narrower range must be proved by the actual upstream relation before it can
replace that contract in a full-model guarantee.
