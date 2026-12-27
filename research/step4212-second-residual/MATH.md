# Exact RNE and shared second residual

The old production floor conversion remains reproducible at
189feacca7f73a0acce6faadcaaf1d90ed212258 and in the Step 4.2.11 evidence.
The approved production migration uses RNE at both conversion instances.
This intentionally changes LN2 and its downstream integers.

Let s=2^k, h=s/2. The existing nearest-even integer relation is
x=s K+R, K=2H+P, P in {0,1}, -h <= R <= h.
AP=h-1+R, AM=h-1-R, FP=P AP, FM=P AM and
0<=FP,FM<s force -h<R<h when K is odd. Even K allows endpoints.
These conditions define RNE uniquely for positive and negative integers.
All ranges and products are retained. The virtual-output adapter replaces
a separate commitment to K by K=2H+P evaluation against committed protocol
auxiliaries; a virtual range claim on K is merged with every consumer.
Prepared auxiliary roots and proofs are bound before downstream challenges.
No independent source or rounded-result PCS commitment is introduced.

The first instance derives k=51-12=39, uses the existing signed 19-bit
LN2 input contract [-2^18,2^18-1], and retains all LN scheme-A relations.
The second derives k=26-12=14 from the MLP output and target precision.
Its input bound follows the authenticated static weight column sums and
the upstream GELU contract, rather than the samples. The conversion derives
its quotient width from that bound. Graph compilation checks that the
source interval minus the reconstructed sK+R interval lies strictly inside
the centered Goldilocks domain. Protocol auxiliary widths are bounded by
the existing nearest-even configuration limit of 59 input magnitude bits;
the linear and Boolean-product residuals do not wrap. Host operations use
checked i128 derivations before storing i64 outputs.

For the fixed Q14 GELU/Q12 c_proj configuration, the certified c_proj
absolute bound is 3441523364982656. Thus |M12|<=ceil(bound/2^14)
and |Y12|<=2^18+ceil(bound/2^14), far below the centered field limit
9223372034707292160. Token count is not a reduced axis of these elementwise
relations, so the same bounds apply at T16/T64/T512. Basic configuration
tests are distinct from full proof acceptance.

Each RNE contributes at most 2^-13 absolute real-unit error. At fixed
c_proj output, the two rounding contributions together are at most 2^-12.
This bound does not include propagation of the first conversion through
LN2 and the MLP. That propagated effect is measured separately; sample
error statistics are not a global numerical bound.

One Q12 tensor is computed once by the first conversion. LN2 and Add2
claims share its DataNode identity, merge per native feature chunk, and
reduce through that same conversion to Residual1. Public final output
creates the initial claim. Add2 reduces it into the shared skip and M12
claims; M12 reduces to c_proj, which remains virtual. Split feature claims
recombine with the exact multilinear feature-axis weights, including zero
feature padding. Every chunk evaluation remains an upstream obligation.

Inactive token rows follow the existing authenticated static padding
semantics inside the MLP. Final public padding is zero; its internal
evaluation substitutes the deterministically derived rounded padding row.
The shared skip padding remains zero. No padding values are supplied
freely by the prover.
