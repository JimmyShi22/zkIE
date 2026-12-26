> Historical component checkpoint: the later B whole-model measurement and current limitations are in [ABD-REPORT.md](ABD-REPORT.md). Statements below retain their original component scope.

# Candidate B: arithmetic design checkpoint (not an implemented proof)

For each row, X and A use Q51, D is positive Q39, and Z uses Q12. Define the Euclidean mean with sum X = 768 A + rA and 0 <= rA < 768. For each i, v_i=X_i-A and v_i=D z_i+r_i, 0 <= r_i < D. These are signed integer equalities, not merely field equalities. Negative v uses floor division. Require a certified positive bounded D, signed bounds for v and z, bounded remainders, and non-wrapping or explicit limb/carry constraints for all equalities.

With epsilon represented by an exact bound or rational, define s^2=(sum v_i^2/768)/2^102+epsilon and D*=2^39 s. The ideal centered, normalized real value is u_i=v_i/(4096 D*). Let w_i=v_i/(4096 D)=(z_i+r_i/D)/4096. The continuous normalization value is S(D)=sum w_i^2+768 epsilon 2^78/D^2=768(D*/D)^2. The rounding discrepancy satisfies |sum w_i^2-sum z_i^2/2^24| <= (2 sum |z_i|+768)/2^24. Thus, if a proven epsilon term differs from 768 epsilon 2^78/D^2 by at most eta and the proven normalization residual is <= tau, then |S(D)-768| <= Delta=tau+eta+(2 sum |z_i|+768)/2^24. For Delta<768 put delta=Delta/768: sqrt(1-delta)<=D*/D<=sqrt(1+delta). Each legal solution then obeys |z_i/4096-u_i| <= 1/4096+(|z_i|+1)/4096*(1/sqrt(1-delta)-1). This is conditional on every stated constraint, including its actual integer/field implementation, and does not establish uniqueness or A-equivalence.

The epsilon auxiliary cannot be free: its relation to D and the quantized real epsilon needs a checked quotient/remainder or equivalent integer relation with a certified approximation error eta. A convenient positive quantized square-root term also requires a certified square-root bound; squaring or multiplying such terms may itself exceed the Goldilocks centered range. No single field equality may stand in for an overflowing integer operation.

For the currently admissible A residual range |X|<=2^57, even the raw 768-term sum can approach 768*2^57, exceeding the Goldilocks centered range. Partial signed sums with proven bounds and an explicit multi-limb/carry final equality, or a separately justified equivalent range-constrained construction, are required. Likewise |X-A| can approach 2^58, the associated products and epsilon scaling can exceed one field element, and square sums may exceed host i128 in more general configurations. Bucket T affects row count and padding, not the per-row N=768 bounds; each bucket still needs explicit bounds and proof layout validation.

This derivation is only an initial condition and error envelope. No feasibility, uniqueness, proof cost, implementation, acceptance, or actual performance conclusion is established. A remains the saved implementation.

## Public-constant epsilon option, conditional
For fixed epsilon=1/100000, N=768 and a configured k, the verifier can publish c=floor(sqrt(N epsilon)*2^(39+k)), checked with exact integer inequalities once. Prove c=H D+rH and 0<=rH<D. Then H/2^k approximates sqrt(N epsilon)*2^39/D with absolute error less than 2^-k*(1+1/D), assuming positive D. Constrain H^2 and a further power-of-two division/remainder to represent its square. A certified lower bound Dmin makes the resulting square error eta explicit. For k=20, c fits in 56 bits; this observation alone does not prove all products or the normalization relation fit in the field. In particular Z*D still needs its own integer-safe relation, and proof of a suitable Dmin must not be inferred from the observed samples. The cost of these relations and any limb decomposition remains unmeasured.

## An illustrative global envelope, not a selected configuration
If the relation itself establishes sum(z_i/4096)^2 <= N+tau, Cauchy-Schwarz gives sum |z_i| <=4096 sqrt(N(N+tau)); no sample extrema are needed. With tau=0.5, epsilon-term error eta=0, N=768, the preceding bound yields Delta <=0.5+2 sqrt(768*768.5)/4096+768/2^24 <0.876. For any legal z, |z_i|/4096 <=sqrt(768.5), and the preceding formula bounds the normalized scalar difference from the ideal centered input by about 0.0162. Multiplication by the actual quantized gamma requires a separately bound static weight; the observed certified gamma encoding has max |gamma_int|=6189, giving an indicative upper envelope below 0.025 before the final output rounding and epsilon approximation. This is a conservative derived bound, not a measured error or claim that the bound is attained. A nonzero eta, mean quantization, public-constant certification, final product rounding, field/host capacities, and all constraints must be incorporated before adopting any budget.

## Candidate mean representation
A possible approach to the overflowing mean is an integer limb representation, not a single modular sum. For radix b=2^30, write X_i=b h_i+l_i and A=b h_A+l_A with 0<=l_i,l_A<b, and define sum l_i = N l_A + r_A + b c and sum h_i = N h_A - c. Range-check every signed high limb, low limb, carry, mean remainder, and intermediate sum. Under the candidate |X_i|<=2^57, the individual low sum is less than 768*2^30<2^40, and high limbs and their partial sums also fit the centered field. These checks, including limbs bound to the original X/A and correct carry limits, are necessary; the equations here are a construction sketch only and have not been implemented or tested. The Z*D product similarly needs a checked limb/carry construction, or another proven bound strong enough to prevent wrap, before it can be used. Their total proving cost remains unknown.

## Offline sample and non-uniqueness
`fused_reference.py` uses exact integer rational-square-root floor to choose D and Euclidean floor for both mean and Z. It evaluates the saved 60-row input with genuine quantized LN2 weights; it does not implement or verify a proof. Against the saved independent-Rescale A integer output, absolute errors were max 0.000732421875, mean 0.00010591612921820747, P99/P99.9 0.00048828125. In one sampled row, D values 664431949728, 664498392922 and 664365506533 all had ideal-epsilon normalization residual magnitude below 0.155 while the latter two changed 96 and 98 Z entries respectively. This is an illustrative non-uniqueness example for a 0.5 tolerance, not a counterexample to any implemented proof or a bound over all inputs. A full derivation and certified fixed-point epsilon term would be required before treating those relations as a candidate protocol.

No B proof, integrated Model, complete error guarantee, A/B cost comparison, or final B acceptance has been completed. The saved A commit remains the baseline; these findings do not show B impossible.

For the same saved FP32 capture (SHA256
`d92acb6c0d6a53db8f963ddc676ec33ff3c84354f1d78f1f4e1b1fe8c3cc9ec5`),
the offline B output absolute error was max 0.002257586, mean 0.000327619,
P99 0.001122984, P99.9 0.001425261. These figures are conditional on the
specific offline divisor choice and are not bounds for all permitted divisors.

`fused_constraints.py` is a separate offline integer-only sketch for a
possible radix-split mean and product and the public-constant epsilon term.
On the saved 60-row fixture it accepted 60 rows and rejected seven simple
witness mutations. It also checked four synthetic constant or signed-endpoint
rows; these are integer-reference checks, not proof tests. Its Q24 tolerance 0.5 and D/Z/input ranges are illustrative
candidate choices, not approved error budgets. It does not implement PCS,
Claim routing or transcript binding, and these checks do not establish field
soundness or user-facing Model acceptance. In particular, the existing generic
dynamic floor-division component currently limits denominator width to 30
bits, so it does not directly support this Q39-scale D. A safe generic relation
and its signed/limb, epsilon and no-wrap constraints remain to be developed and
validated before comparing B proof cost or selecting it.

## Candidate integer budgets for further implementation
The offline sketch uses |X|<2^57, |A|<2^57, 2^30<=D<2^47,
|Z|<2^17, H<2^27, and radix 2^24 for the ZD product. Then
|X-A|<2^58 and 0<=R<D. With D=d_hi*2^24+d_lo, both
Z*d_hi and Z*d_lo fit below 2^41 in magnitude. Split Z*d_lo using
Euclidean floor, constrain the carry and the combined high limb, and require
that high limb fit within signed 36 bits before recomposition. The resulting
integer equality has terms below 2^60 and must still be shown to have no
Goldilocks wrap for every permitted value. The separate remainder constraint
0<=R<D and all limb decompositions must be proved, not assumed. For mean,
radix 2^30 low sums are below 2^40 and high-limb sums below 2^38. For
normalization, sum Z^2 is below 2^44, H^2 below 2^54, and the Q24
epsilon term is floor(H^2/2^16) with its own checked remainder.
These are per-row bounds, so T16/T64/T512 change row counts and padding, not
these row-local bounds. They do not prove graph wiring or protocol soundness.

For k=20, c=floor(sqrt(768/100000)*2^59), and D>=2^30, the absolute
error in H/2^20 is below 2^-20*(1+2^-30). Since the target magnitude is
below 64 on this candidate domain, the resulting squared-term error is less
than 128*2^-20*(1+2^-30)+[2^-20*(1+2^-30)]^2; rounding that square
down to Q24 adds less than 2^-24. This conservative eta must be added to the
normalization envelope above. It cannot be replaced by a sample-derived
bound. The floored Q51 mean differs from the real mean of the quantized input
by less than 2^-51; comparing the centered variance to the exact-mean variance
requires that additional distinction. No implementation of these obligations
or approval of the illustrative tolerance is claimed.

A complete implementation also needs to prove H*D+rH=c without field
wrap. With the same 24-bit D limbs, the component products fit below 2^51;
a separately constrained combined high limb below 2^32 yields a recomposed
product below 2^56. The claimed remainder difference must itself have a
nonnegative bounded representation. For ZD, the reconstructed product and
X-A-R both have absolute values below 2^60 after the declared checks; their
difference is below 2^61, well inside half of the Goldilocks modulus. Mean
limb equations, bounded row sums, H^2 and normalization likewise need the
ranges above explicitly attached to the same committed or virtual data and
verified through the actual proof graph. These comparisons are a candidate
range argument; no completed graph or protocol proof follows from this note.

## Sharper proposed divisor bound
For input X in [-2^57,2^57), the exact centered standard deviation is at
most 64 in real units; epsilon and flooring the Q51 mean add a small,
explicitly bounded amount. Thus a deterministic divisor close to its exact
Q39 value is below 3*2^44. This can be required as an actual proof constraint,
not inferred from samples. Together with |Z|<2^17 it gives |Z*D|<3*2^61.
As |X-A-R|<2^58+3*2^44<2^59, the difference of these two sides is
less than 3*2^61+2^59, strictly below the Goldilocks centered limit
2^63-2^31. Under the explicitly proved ranges, one field product and equality
can therefore represent the true integer product without a per-element limb
split. D must be constrained to the stated non-power-of-two bound; proving
only D<2^46 is insufficient for this calculation. The remainder and slack
ranges, negative Euclidean floor and relation to the very same X/A/Z/D still
require proof. The separate H*D epsilon product and row mean sum still need
their bounded limb constructions. The existing generic dynamic division
API has a 30-bit denominator limit and 44-bit numerator contract, so this
sharper argument has not yet been implemented or tested in the proof path.
The offline integer sketch was rerun with this sharper upper bound: 60 saved
rows, four synthetic edge rows and seven witness mutations behaved as expected;
this remains reference-only evidence.

## Wide floor component checkpoint
`zkie-core::protocols::division::wide_floor` now provides a configurable
Euclidean witness and an isolated proof composed from existing range, affine,
and product components. Its explicit cap slack is needed for the non-power-of-two
upper bound. A release-mode 256-lane component round trip passed, along with
configuration/root and mutated remainder/product/slack/quotient negative
checks. One earlier attempt with four PCS variables returned
`InvalidParameters`; the test uses the existing supported eight-variable PCS
configuration. This component is not yet wired to the tensor graph, mean and
epsilon relations, or the model; it is not B acceptance or a performance
comparison. The caller must authenticate its external input/output roots and
route all claims.

The wide-floor relation is now also available to Graph through a configured
node. An isolated 256-lane Graph test passed proof serialization and verification,
and rejected altered output and denominator cap. Graph proof serialization uses
a new version only when this node appears. A proof saved from the prior A run
was verified in a fresh process by the updated verifier. This remains component
coverage, not fused LN2 or complete B Model verification; the current Graph node
uses its own input/output openings, so its cost and virtual-claim suitability
still need evaluation in the integrated B design.

## Mean through bounded quotient and remainder sums
A later equivalent candidate avoids the Q51 limb mean sketched above. Suppose
all rows use the same positive D and each item proves X_i-A=Z_i D+R_i,
0<=R_i<D as an integer. Let SZ=sum Z_i and SR=sum R_i. Prove -N<=SZ<=0,
0<=RA<N, and D*SZ+SR=RA. Then sum X_i=N*A+RA as an integer,
so A=floor(sum X_i/N). Conversely, the true Euclidean mean gives
sum(X_i-A)=RA in [0,N), and since each R_i<D, it implies
-N<SZ<=0. This restriction therefore does not exclude the intended mean.

The field equations require their own bounded checks: with |Z|<2^17,
|SZ|<=N, D<3*2^44 and N=768, the raw Z sum is below 2^27, SR is below
768*3*2^44<2^56, and both |D*SZ| and the total equality are below 2^58.
All terms and the subtraction are inside the centered Goldilocks interval.
The same X, A, D, Z and R must be bound across the elementwise division,
row reductions and mean check; a sample-level equality is not enough. The
individual R values can be derived as (X-A)-D*Z but their required ranges
must remain linked to the actual wide division relation and claim graph.
This construction is checked by the offline reference on 60 rows, four
synthetic boundary rows and basic witness mutations. It is not yet a Graph
proof, a full model, or a performance result.

The conditional bounded-mean and parameterized epsilon graph components have
also passed isolated Release graph round trips on a 256-lane fixture. The
mean component assumes its quotient, remainder and row divisor have already
been authenticated and range-constrained by the same division relation. The
epsilon test checks its fixed integer constant and an honest computation; its
combined test root is not a standalone soundness claim. Full composition must
prove the epsilon guards separately, bind all shared row values, incorporate
the epsilon output into normalization, and close every upstream claim. These
isolated tests do not demonstrate those composition obligations.

For a saved real T64 first feature chunk (16,384 quotient lanes), the current
standalone wide-floor component measured Commit 0.011909 s, Prove 1.938242 s,
Verify 0.063852 s and serialized component proof 1,092,378 bytes, at PCS 16
threads and 32/10 research parameters. The process peak was 97,496 KiB. This
measurement does not include its surrounding graph, mean, epsilon or output
relations. The A measurement for all three standalone rescale chunks including
merge was 1.108054 s Prove. These scopes differ, so this is a cost warning for
the present implementation, not a complete B-versus-A benchmark or an
impossibility result. Fixture and log hashes are retained in the task evidence.

A provisional combined relation graph now joins the wide-floor divisions,
bounded quotient-sum mean, epsilon guards, normalization tolerance and output
checks. It passed an isolated one-row real-fixture proof and selected mutation
checks, and a standalone T64 component run on 60 real and four padded rows.
The T64 component measured Commit 0.011392 s, Inference 0.048376 s,
Prove 13.300061 s, Verify 0.671108 s, proof 11,217,068 bytes and process peak
253,472 KiB (16 PCS threads, 32/10 research parameters). For padding, this
experiment uses internal beta values in the invalid rows; it does not prove the
final output mask. Its inputs and outputs are independent committed terminals;
there is no binding to the upstream residual or public model output and no
complete Model proof. It is not a fully accepted fused implementation. Compared
with the A LN2-plus-rescale scope (6.924427 s Prove, 0.486604 s Verify), the
measured component is slower in these runs, though its terminal and claim
handling differs. No general impossibility or fully controlled end-to-end
comparison follows from this measurement.

For the illustrative tolerance 0.5, D>=2^30, epsilon correction Q20 and
normalization Q24, the conservative epsilon-term error is less than
0.000122130, giving Delta<0.875290 in the earlier derivation. Consequently
every satisfying solution has normalized-coordinate absolute error below
0.016056 relative to the exact real normalization of the same Q51 integers
centered at the floored Q51 mean. For the committed Q12 gamma values, with
maximum absolute integer 6189, the corresponding output bound is below
0.024504 including one Q12 output floor. This is an upper envelope under the
stated constraints, not an exact attained maximum, not an FP32 equivalence
bound, and not a quality-budget approval. Mean-floor, input/weight quantization
and the native FP32 comparison remain separate. In particular, the raw sample
error is much smaller but cannot certify this global envelope.
