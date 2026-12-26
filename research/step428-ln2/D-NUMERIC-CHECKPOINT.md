# D reciprocal-multiplier exploration: numerical checkpoint

These are offline calculations on the same 60 captured GPT-2 Block 0 tokens,
not a proof or final Model result. The input, native FP32 capture, weight and
A/B references are the same data as the A/B reports. The reference implements
Euclidean floor for the mean, the reciprocal and the final product, and retains
epsilon 1/100000. It computes the variance about the unrounded real mean.
Run reciprocal_reference.py with the fixture paths to reproduce; original
output files and logs remain in the task's authorized evidence location.

| Reciprocal | FP32 max | FP32 mean | FP32 P99 | FP32 P99.9 | Changed entries vs B | Remainder bits |
|---|---:|---:|---:|---:|---:|---:|
| Q7 | .0217340 | .000737721 | .00324344 | .00587210 | 35,479 | 46 |
| Q12 | .00225759 | .000329994 | .00112156 | .00142680 | 3,036 | 51 |
| Q16 | .00225759 | .000327770 | .00112324 | .00142680 | 221 | 55 |
| Q19 | .00225759 | .000327626 | .00112298 | .00142526 | 24 | 58 |

On this sample Q19 is the closest of these four to B. Q16 changes 221 of
46,080 valid outputs; the choice is not yet a proven cost/quality optimum.
The naive remainder bit counts are widths, not measured Range proof costs.
The reference also checks the product split and wrong quotient/remainder
predicates with unbounded host integers. It does not authenticate witnesses,
prove ranges, or establish any property of a proof implementation.

For Q19, using the certified centered-input candidate range
-2^58 <= X-A < 2^58 and epsilon, the reciprocal is at most 165,794,422,
which needs 28 total bits, not 19. With a 32-bit low limb,
L*B <= 712081620183428490 and
abs(H*B + carry) <= 11126275483751030; both are below the Goldilocks
centered limit 9223372034707292160, conditional on those input and B ranges
actually being proved. The complete (X-A)*B and squared normalization
terms still exceed one field element and require separately constrained limbs
and carries. These scalar bounds apply to every row for T16/T64/T512; they do
not establish the capacity or measured performance of an entire proof.

The narrower input envelope |X| <= 64 (Q51 integer magnitude <= 2^57)
implies a positive Q7 reciprocal, but the centered-value bound alone permits
a wider range. An abstract row within that wider centered envelope can round
Q7 B to zero and is explicitly rejected by the reference; this is not a claim
that such a row occurs in actual GPT-2 inference. Unsupported configurations
must be rejected or their additional range constraint proved.

All four configurations still need the exact multi-limb normalization and
remainder constraints, actual reuse of authenticated Range bit witnesses,
complete Claim closure, model integration, independent proof verification and
negative controls. The current Range proof keeps its bit roots/data internal;
the necessary reusable interface is not yet in place. No D proof, no
measured D PCS counts and no final recommendation are claimed here.
