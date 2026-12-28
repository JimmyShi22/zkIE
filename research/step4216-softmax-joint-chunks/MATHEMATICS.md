# Joint input decomposition: scope and obligations

For the existing frozen node configuration, write
`a=2^37`, `h=2^36`, `K=12*2^14`, `B=2^62`, `L=B/a`.
The existing production path establishes
`Xm-C+kB+h=a*(I-K-t)+R`, `I,t,R>=0`, `I*T=0`,
`T=kL+t`, `0<=t<L`, `0<=R<a`, with bounded row C and k;
the tagged EXP Lookup binds I and its endpoint flag. These are joint
obligations: a field equality by itself is not an integer range proof.

In the candidate layouts R is split as 16+16+5 or 13+12+12 bits and the
25-bit low tail as 16+9 or 13+12. Their weighted recombination is exact when
each limb has its own authenticated range. A non-power-of-two cutoff is not
a limb boundary: the EXP table and its active prefix must still enforce the
configured 196609 valid indices, zero endpoint and output. Existing remainder
bits also bind the half-offset endpoint rule; replacing them requires another
properly bound proof, not an unverified host-side check.

The experimental packed-query program commits one 8-lane query domain, puts
the EXP lane and five limb lanes into it, proves a heterogeneous indexed
Lookup, projects five input lanes, and proves affine reconstruction of R and
the low tail. A second measurement additionally projects the output lanes,
proves per-lane class relations, and range-proves the EXP output. Those extra
relations are a conservative design point, not the only possible design.

**It is not a complete replacement.** The probe does not authenticate the
valid table prefix, connect the endpoint flag to the existing remainder-bit
rule, or bind the result to the production masked-score/C/high-tail/row claims.
It does not prove Model Claim closure. Its generic Lookup contains physical
padded rows and must not be used in production without those extra obligations.
Its measured times therefore cannot be presented as complete Softmax cost or
a full-model speedup. Directly enlarging the query domain also increases
commitment, opening, allocation and table costs; one decomposition does not
imply one free table or one query per original value.

The existing checked residual bound from the baseline remains the applicable
Goldilocks lifting argument. The new integer-only boundary script checks
selected extremes, negative half cases, cutoff neighbors and reconstruction;
it does not replace the bounded proofs or establish the missing bindings.
