# Step 4.2.7: residual design

The block has one public input X, used by both LN1 and the residual. Its graph
DataNode and numeric configuration are shared. The public statement binds X;
the verifier evaluates that same X at each required point. Consequently the
residual branch does not need a new commitment, opening, or artificial claim
merge. The LN1 branch retains its existing input binding. For non-public shared
inputs, claims still require routing and, where necessary, merging.

The final public Y is evaluated by the verifier. With s derived from the frozen
output and input fraction bits, the generic affine relation reduces the Y claim
to the virtual projection claim and the directly evaluated input claim:
Y = O + 2^s X. For padded rows the public projection claim accounts for the
linear bias before masking; the final residual output remains zero. No division,
rounding, residual range proof, or projection output commitment is introduced.
The request, graph, scales and range parameters are bound by the existing model
and DAG identities. The new residual relationship changes those identities and
the proof version; earlier proof bytes are not claimed compatible.

For Q15 probability, certified nonnegative P and row sum at most 2^15+e,
certified |V| <= 2^27, and authenticated Q12 projection weights and Q51 bias,
we bound each context by (2^15+e)*2^27 and each projection output channel by
this bound times the sum of its absolute weight integers plus |bias|. The
maximum over channels is checked with exact integer arithmetic. The Q12 input
range [-32768,32767] contributes at most 2^15 * 2^39 = 2^54. The sum is checked
against both the centered Goldilocks range and signed host arithmetic. A
configuration that cannot satisfy these checks is rejected. These are bounds
from enforced constraints and authenticated static parameters, not sample
extrema. Bucket details and margins are in evidence/bounds.json.

The independent reference computes the exact integer expression on the same
captured input, with the native FP32 values used only for offline comparisons.
No LN2 operation is implemented or executed by this study.
