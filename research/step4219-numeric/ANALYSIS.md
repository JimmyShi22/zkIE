# Step4.2.19.2: numerical basis and residual-order analysis

This is offline machine-learning arithmetic research, not a new proof path or a
production configuration. Existing protocols, formats, identities and default
Scheme A remain unchanged. The earlier binding Review is independent.

## Native768-dimensional orthogonal construction

For row vectors, use `u=xR`, with `R=Q3⊗H256`. `H256` is the Sylvester Hadamard
matrix divided by16. The three columns of `Q3` are `(1,1,1)/√3`,
`(1,0,-1)/√2`, `(1,-2,1)/√6`. Thus both factors are orthogonal and
`RRᵀ=I768`. This transform contains all768 coordinates; there is no padding,
truncation, projection to a smaller space, or learned calibration. The inverse
is `x=uRᵀ`. The construction is independently implemented from these elementary
matrix definitions, not translated from a third-party implementation.

The frozen study rotates existing Q12 integer units in float64, then records
nearest-even rounded Q12 storage. The real transform is invertible; rounded
storage is not exactly invertible. Each stored coordinate has at most half a
Q12 unit of basis-encoding error under exact arithmetic. Its inverse error has
L2 norm at most `√768/2` integer units, hence each original coordinate is within
that bound. Floating evaluation has separate numerical error measured by inverse
and norm checks; this is not an interval-certified transcendental implementation.
The full-model experiment also re-encodes static weights and explicitly rounds
inverse-transformed LN inputs, so its error is not bounded by one rotation alone.

## LayerNorm and complete real-model transformation

Let `v=1ᵀR` (a row) and `u=xR`. The original mean is `uvᵀ/768`; centered
coordinates in the new basis are `u-(uvᵀ/768)v`. The variance is their squared
norm divided by768. An ordinary LayerNorm that subtracts the mean of `u` is
therefore generally wrong: our rotation does not preserve the all-ones direction.
Tests demonstrate this non-equivalence and validate explicit inverse adaptation.
For this particular tensor-product construction, `v=√768 e₀`: the original
mean direction becomes coordinate0. Generalized centering is therefore exactly
zeroing that coordinate in real arithmetic, and variance is the remaining
squared norm divided by768. This offers a possible cheap real-model adaptation,
but does not preserve the old integer mean/floor/affine stages automatically.

For a following linear with original `diag(gamma)W`, a real-arithmetic adaptation
can fuse `Rᵀdiag(gamma)W` and `beta W+b` into static weights/bias. It still needs
the correct centering direction and epsilon; arbitrary rotation does not justify
replacing LN by ordinary RMSNorm. An alternative is to center the entire residual
stream, including WTE/WPE and every residual-producing projection and bias.
Then RMS normalization of that centered stream is sufficient in real arithmetic.
This changes the represented hidden state and requires a consistent rewrite of
all residual branches, both LayerNorm instances and the final LayerNorm. The
uniform component discarded by centering is invisible to later ideal LayerNorm,
but that statement does not preserve Scheme A floor means, sqrt offsets, affine
rounding or per-stage integer values. Neither alternative is production-equivalent
without additional numerical semantics and implementation decisions.

For a residual-basis rotation alone, embedding vectors become `eR`, attention
output weights/bias become `W_oR,b_oR`, and MLP output weights/bias become
`W_pR,b_pR`. The skip branch must stay in that same basis. Our complete numerical
control implements these static rotations but uses an explicit inverse before
each unchanged Scheme A LayerNorm, avoiding an untested RMSNorm replacement.
QKV, attention, Softmax, GELU and MLP expansion remain in their original bases.
The explicit inverse is a runtime operation and an additional rounding point;
it is a feasible research control, not a claim of optimal static fusion.

For tied embedding/head weights E, an ideal final normalized output y can be
rotated and multiplied by `(ER)ᵀ`, preserving `yEᵀ`. However gamma/beta affine
fusion or centering produces a generally different head matrix and possibly a
nonzero vocabulary bias. It cannot be represented as the same simple raw
embedding table without retaining those extra operations. Our control keeps one
source quantized E, a separately encoded rotated embedding, and the original
head after inverse/LN; it does not claim one physical encoded table or commitment.
Quantizing `ER` is not identical to rotating a quantized E. This experiment
explicitly rotates existing .18 Q12 weights then re-encodes them; results apply
to that order only.

## Observation versus capacity

An orthogonal transform preserves L2, not the coordinate-wise interval. With
only `|x_j|≤B`, `|(xR)_k|≤B∑j|R_jk|≤√768 B`; the maximum actual column L1 norm
of this R is `16√3`. Smaller observed coordinate maxima do not certify a smaller
uniform port contract. A separately authenticated norm/structure bound would be
needed to justify a smaller formal range. This work does not create one.

For the unchanged Q51 residual strategy, aligning a signed-b-bit Q12 skip input
multiplies it by2^39. Already signed25 includes `-2^24·2^39=-2^63`, outside the
Goldilocks centered interval by2^31. Projection addition requires further margin.
The observed rotated signed width therefore cannot alone authorize production
Q51 accumulation. Rotating projection weights changes their per-channel L1
bounds; even when observed hidden widths shrink, full-domain capacity must be
re-derived. QKV output ranges also depend on LN adaptation and any fused weights,
not just the residual storage width. T16/64/512/1024 sample lengths do not change
these per-token facts; attention and whole-model contracts remain separate.

A conservative floor-mean radicand bound for768 inputs of signed b bits is
`ceil(768(2^b−1)^2/4)+768+128849`, inherited from the .18 analysis. For b21 it
needs50 bits; b24 needs56; b25 needs58. The current production LN1 Sqrt40 and
LN2 Sqrt48 are not justified for a uniform b25 full-model input merely because
the sampled rotated storage is21bits. Our inverse-LN control still requires
that wide original-basis analysis. Likewise, accepting Q signed29 and K
signed31 would give the simple64-term dot bound `64·2^28·2^30=2^64`, beyond
Goldilocks centered capacity; the sampled61-bit Score does not cure that static
contract issue. A generalized-centered implementation and tighter authenticated
relations would be separate work, not conclusions of this census.

## Residual1 rescale-before-add identity

Let `a=2^s`, `h=a/2` for `s>0`, integer Q12 skip X, and integer higher-precision
projection P. Half-offset Floor is `Q(P)=floor((P+h)/a)`. Exactly over integers:

`floor((aX+P+h)/a) = X + floor((P+h)/a)`.

This includes negative values and both signed tie directions because floor is
translation-equivariant by integers. It does not require P positive and does not
use truncation toward zero. For s=0 the identity is trivial; exact upscaling also
commutes with integer addition under its corresponding scale convention.

Current Scheme A pipeline (.18 shared numeric kernel and production reference)
forms `X·2^39+P` in Q51, then half-offset Floor rescales39bits. The alternative
rescales P first and adds X in Q12. The integer result is equal **provided** both
paths represent the same mathematical integers and no bounded-host overflow,
field wrap or early saturation occurs. P, shifted X, sum, added half-offset and
output bounds must each be checked for the chosen implementation; algebraic
equality is not permission to ignore those conditions. The second order can
avoid a large intermediate but would change the production graph/relations and
requires a separate future decision. This research changes no production order.

Tests use Python unbounded integers for shifts1/14/39, negative/positive quotient
endpoints, remainder0/half±1/half/last, and skip translations including signed24
endpoints. A separate saved-real-tensor comparison checks the identity on actual
.18 Residual1 data where available. No new proof or security claim follows from
these numerical checks.
