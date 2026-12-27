# General virtual claims and commitment boundaries

A produced tensor is routed to its producer by default. Multiple pending
claims are joined by the existing transcript-bound equality-polynomial and
sumcheck merger. Compute/witness storage is independent of commitment.
Static model data is authenticated and cached for the same immutable numeric
configuration and PCS parameters. Public deterministic causal and active-row
masks are evaluated by the verifier as MLEs from the bound shape and length.
LayerNorm A/B and Softmax C remain individually committed and constrained.

The Block proof starts with its public output evaluation, then reduces through
Attention×V and Softmax to score and fused QKV. The score contraction takes
its downstream evaluation directly. Score masking and subtraction of C route
through generic public-product and affine-column reductions. Sum and
normalization-delta range proofs return claims; each row-sum claim becomes a
P claim, and all P claims merge before the product with the public causal mask.
The original low and high range checks and bit-tensor proofs are retained.
The Q, K and V range proofs likewise return input claims to be merged into the
fused projection proof. The verifier checks request-bound layout, length,
padding, mask, range, lookup and all returned claims.

The current indexed LogUp interface requires independent commitments to its
query index, query value and table to bind its inverse identities. The EXP
output and clipped index are retained at that boundary. RNE and bounded-max
protocol internal columns continue to use their committed proof interfaces;
these are not asserted irreducible. The public constant operand of maximum is
substituted directly, without a zero tensor commitment or range proof. Further
virtualizing LogUp queries or the internal RNE/max columns needs a compatible
generic reduction and complete request/transcript binding; it is not assumed
safe merely from observing equal intermediate values. Protocol-internal bit,
inverse and multiplicity witnesses remain independently bound as required by
the existing protocols. The public input X is still authenticated by the
existing LayerNorm terminal path. See the report for actual measured scope
counts and remaining work.
