# Integer equivalence and constraints

Let q be the signed RNE Q12 quotient of the Q24 c_fc input, c=5*4096,
and S=2^(Fout-Fin)=4. The approved signed baseline table defines exact
integer targets. Its interval certificate and rational tail bound remain
in step4210-gelu. This stage changes representation, not the real target.

## Two even decompositions

H(x)=G(x)-x/2 is even. At the selected scales, S*q/2=2*q is an even integer,
so RNE translation, including ties, gives Y=2*q+RNE(2^14 H(abs(q)/4096)).
For a clipped half-table, the H tail requires adding 2*(abs(q)-u).
Using abs(q)=2*ReLU(q)-q leaves Y=4*ReLU(q)+T_H[u]-2*u.

C(x)=G(x)-ReLU(x) is even. Translation by S*ReLU(q) is even when Fout>Fin,
so Y=S*ReLU(q)+T_C[u], u=min(abs(q),c), is exactly the same rounded integer.
T_C[u]=T_H[u]-2*u at the selected scales. Both need sign/absolute value and
clipping; C folds the last linear correction into the static table and
removes one index term from the final affine opening. H was not implemented
or benchmarked as a second full proof, so no measured speedup over H is claimed.

For Fout=Fin, an odd translation can reverse a nearest-even tie.
For H, Fout=Fin+1 has the analogous odd-translation issue. The new correction
variant explicitly requires Fout>Fin, rejecting equal/lower output precision
instead of silently changing tie semantics. The approved table and variant
are frozen and bound. C=4 remains a defined piecewise approximation, not a
universal correctly rounded GELU tail; selected C=5 retains the prior bound.

The prior rational bound gives |G(x)-ReLU(x)|<2.335136e-7 for |x|>=5.
This is below half a Q16 unit, hence also half a Q14 unit. At a representable
input grid point with Fout>=Fin the ReLU contribution is integral, so the
correction rounds to zero, including the C=5 endpoint. Zero itself is exact.
The entire 40961-entry signed baseline grid is reconstructed exactly by the
20481-entry correction table; compare.py also checks every real output integer.

## Reuse the rounded quotient sign, not the input sign

RNE proves q in [-2^(w-1),2^(w-1)-1], w=input_bits-shift+2.
Its offset bit encoding is q+2^(w-1). The highest bit b is therefore one
exactly when q>=0, including q=0 after rounding a small negative input.
Core range::bit_slice authenticates that exact bit plane using its original
range commitment; no second decomposition, bit commitment or Boolean/range
argument is made for the sign. A small committed slice and its projection
openings are retained because the existing pointwise-product interface uses
committed operands. p=b*q is ReLU(q). Product and source range jointly bind it.

No sign is inferred from an unrounded input or unverified host computation.
RNE retains the original signed remainder, parity, tie and capacity checks.
The shared-bit range transcript uses a new explicit domain version.

## Exact clipping without either Max

Keep u (lookup index), d=2*p-q-u and e=u-c. Prove:
- 0<=u<=c, using the same two bounded-index ranges;
- 0<=d<2^w;
- the affine definitions of d and e;
- d*e=0, with a transcript-derived public zero-output evaluation.

Since a=2*p-q=abs(q), d=a-u>=0. If d=0, u=a<=c. Otherwise e=0, hence
u=c<=a. Therefore u=min(a,c) exactly, including a=c. No free branch bit,
comparison approximation or statistical tolerance is introduced.

The zero-product relation uses the field's integral-domain property.
Both factors have unique bounded integer encodings below the modulus;
a nonzero integer factor in these intervals cannot represent field zero.
It is not interpreting a potentially wrapped product as an integer zero.
For the selected configuration even the full product magnitude is below
2^44*2^15=2^59. For wider supported source-scale combinations the logical
disjunction argument does not require materializing a wide integer product.
All affine operands (q,p,d,u,e), sign products and final scale alignment fit
the centered field under the validated configuration; host conversion uses
checked i128 for the final multiply/add. The existing upstream absolute
contract remains 12586235205000288, not an observed sample range.

The lower index bound is deliberately retained. Although indexed LogUp
binds index/value pairs to a padded table domain, that domain alone does not
distinguish unused padding entries from valid entries. The upper bound
excludes every padding index. We do not remove index constraints based on
honest-prover multiplicities. The native table is one shared commitment,
domain32768, independent of query domains16384/65536/524288.

## Claims and scope

c_fc input remains virtual and is closed by Linear Direct Claim upstream.
The public GELU output is an affine evaluation of correction and ReLU.
Intermediate RNE, sign-slice, ReLU, index, correction and clipping witnesses
retain the existing protocol bindings; no independent c_fc/output commitment.
The reused bit projection adds an authenticated opening of the same bit root,
not a duplicate bit commitment. Range/merge reuse inside the range protocol
is unchanged; no claim of eliminating every intermediate PCS is made.

T16/T64/T512 use the same per-entry bounds; GELU never sums across tokens.
Feature chunks share one table. Public Padding is still zero with the
existing authenticated static-padding-row routing. Precision, variant, table
hash, model publication and DAG identity change explicitly. Old signed-table
proofs are intentionally not accepted as proofs of this new relation version.
