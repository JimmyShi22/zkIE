# Integer contracts and conservative composition

This is an equivalence argument for the existing integer computation, not a claim
about the cryptographic security level of the complete system.

## Score: retain the existing check

Authenticated Q/K signed29 intervals are [-2^28,2^28-1]. With 64 features the
absolute dot-product envelope is 64*2^56 = 2^62, independently of token bucket.
This fits the centered Goldilocks interval, but does not imply the existing
inclusive [-2^60,2^60] Score contract. The latter is enforced by the bounded
virtual claim and consumed by Softmax. Its removal is not justified by these
premises. The explicit Score check is retained for every bucket.

Replacing the contract by +/-2^62 would also require reviewing the currently
bound C interval and Delta arithmetic. This change is not made.
No observed input maximum is used as a range premise.

## Joint relation

Let a=2^s, h the configured rounding offset (0 or a/2), and K>0.
The original computation is q=floor((D+h)/a), I=max(q+K,0).
The composition commits D,I,T,R and verifies:

    D+h = a*(I-K-T)+R
    I >= 0, T >= 0, I*T = 0, 0 <= R < a, D <= 0.

Ranges and the equality imply q=I-K-T by Euclidean division, including negative
inputs and signed ties. Complementarity then uniquely determines I=max(q+K,0)
and T=max(-q-K,0). Since h<a and D<=0, q<=0, so I<=K. Consequently no padded
EXP table row can be queried; the authenticated actual table is rows 0..=K.
The original table and its zero lower endpoint are unchanged.

The implementation reuses existing Range, Affine, Product and heterogeneous
indexed Lookup protocols. It does not introduce a new cryptographic primitive.
The quotient is no longer stored/committed. Four explicit ranges remain:
D in [-(2^62-1),0], I in [0,2^ib-1], T in [0,2^tb-1], R in [0,a-1],
where ib=bit_length(K), tb=bit_length(max(-q_min-K,0)).
For Q14/-12, these are 62+18+25+37=142 bits, versus 229 bits in six old checks.

## Relation lifting and upstream implications

Core validates all integer ranges before using the equalities. If p is the
Goldilocks modulus, let lo=-(2^input_bits-1), imax=2^ib-1, tmax=2^tb-1,
rhslo=a*(-K-tmax)-h, rhshi=a*(imax-K)+a-1-h.
It requires lo-rhshi>-p, -rhslo<p and imax*tmax<p.
The equation residual and nonnegative product thus have no nonzero multiple of
p in their possible integer intervals. No equation is used to justify the
ranges needed to lift itself.

Graph retains Score in [-S,S], S=2^60, and both C bounds:
C in [-S,S+2^55]. Masked Score is still in [-S,S].
Thus the existing authenticated Delta relation yields D>=-2^61-2^55.
Combining this with the retained D<=0 proves the entire old numerator interval.
For supported shifts 37/39/41 it also implies the old quotient interval
[-(2^(62-s)-1),0]; the removed quotient range therefore adds no obligation
on this graph. The graph Delta equation itself also lifts: D's explicit
62-bit range and the Score/C intervals bound its residual strictly inside
(-p,p). This argument applies unchanged to T16/T64/T512.

## Retained checks and limits

This candidate intentionally retains D's nonpositive range and I's nonnegative
range. It does not claim the proposed remainder/endpoint-marker replacement
has been implemented. For that proposal, the grid-zero endpoint is I=K;
I=0 is the lower-tail endpoint. A table-output value of zero is not by itself
a unique marker of either endpoint. No new table-marker column, extra bit
linkage or Lookup variant is introduced in this round.

The relation/proof encoding and graph/model identities are versioned. Integer
outputs, rounding, table contents, accepted Score contract, masks and security
configuration remain unchanged. Old saved proofs remain reproducible with their
old verifier; they are not relabeled as the new proof format.
