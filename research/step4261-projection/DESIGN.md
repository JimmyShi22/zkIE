# Output projection claim and precision design

The verifier derives a public-output evaluation claim from the request-bound
output at its natural padded row/feature domain. General Linear subtracts the
authenticated bias evaluation and reduces that claim through the existing
matrix relation to input and weight claims. The output and accumulator have
no independent commitment or opening. Weight and bias commitments remain
authenticated. A downstream operator can instead provide the output claim.

For Q39×Q12, write X = 32Q + R with Euclidean floor, including negative X.
The existing virtual-input range protocol proves the full signed 44-bit Q range
without a Q commitment. Its Q claim and the three blocked-view claims returned
by Linear are merged; the merged point opens the separately committed,
5-bit range-checked R. The resulting X evaluation is passed to the existing
Attention×V producer. The claim merge, remainder root, request, dimensions,
static weights and frozen numeric parameters are bound by the respective
protocol contexts and model identity. The integer interpretation uses the
checked centered-field bounds; samples do not establish those bounds.

The full Q range remains required in this implementation. Knowing only the
upstream X bound and 0 ≤ R < 32 does not by itself establish a bounded integer
quotient from an equality in the field: an integer-lift or equivalent
divisibility/range constraint must also be enforced. No narrower range is
claimed. The remainder commitment and bit-decomposition commitments are kept.

For Q44×Q7, there is no rescale node or floor witness. The three blocked-view
input claims are mapped to the native Context and merged directly before
returning to Attention×V. The row/feature output is still Q51. The two instance
configs, weights and model identities are separate. The output Context is
virtual in both configurations.

Capacity calculations are conditional on already enforced P nonnegativity,
per-row sum bound, V signed range and authenticated quantized W/bias. For each
output column k, use B_k = B_X Σ_j |W_jk| + |b_k|; each product and partial
absolute sum is bounded by the same column sum. A future residual bound is
conditional on its input contract and is not a proof of a residual operation.
The floating-point comparisons use the same captured native inference; they are
sample measurements, not proof constraints or worst-case guarantees.
