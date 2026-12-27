# Reduced fixed-point block: design and acceptance

The experimental block uses three tokens, four hidden channels, two attention
heads and sixteen MLP channels. The seed fixes generated weights and biases;
the request contains a 3-by-4 integer input in [-32, 32]. Q8 represents the
main tensors. EXP terms and LayerNorm variance use Q16; each explicit division
uses nearest, ties to even. The integer graph retains both residuals, both
LayerNorms, Q/K/V projection, causal Attention, output projection, MLP and
the fixed piecewise-linear GELU.

Each graph value is a 256-lane multilinear table. Bit permutations, one-bit
broadcasts and reductions repack tensor axes and route evaluation claims;
they are not arbitrary gathers. Causal Softmax proves a row maximum, selects
the original valid entries with a verifier-owned mask, applies the fixed Q8
EXP table and zero-tail rule, sums the valid terms and performs integer
normalization. Masked entries are zero in the probability output.

Static weights, biases, masks, scales and lookup tables are verifier-owned
static DataNodes. EXP and GELU each route their table claims through explicit
input ports to those terminals; the table commitments are also bound in the
relation configuration. The numeric graph records each port's raw integer interval,
fractional-bit count, rounding and conversion configuration, plus a loose
non-worst-case quality budget. Relation parameters, backend parameters,
static commitments and graph topology are included in ProofDAGId. The proof
file includes that identity, but the verifier must independently approve it.
Inference computes its own witness; context reuse requires an exact request
key. Verify consumes the output, commitments and proof without rerunning
the integer graph.

The interval compiler propagates fixed input and static-weight bounds through
the graph, using the ranges proved by nonlinear relations and rejecting an
intermediate envelope outside centered 2^60. This argument is conditional on
those component constraints; it does not show that every request in the
syntactic input range satisfies every component's narrower proving domain.
Quality budgets are estimates, not mathematical error guarantees.

For shared intermediate values, each needed claim is either routed separately
or combined with a transcript-bound sumcheck before further reduction. The
terminal opening still authenticates every remaining claim. A separate
uniform-Boolean guarded selection demonstrates a proven inactive edge,
including a shared input that remains required by another branch. It is not a
general implementation of all possible conditional protocols.

Acceptance evidence consists of independent integer replay, real proof
generation and independent verification, graph/terminal claim tests, input,
output, intermediate commitment, static commitment, proof-item and opening
rejection tests, and recorded stage and node timings. All data and parameters
are experimental; 32-bit backend parameters are used for tractable research.
The current proof serialization has a 64 MiB inner limit and this small block's
proof is close to it. No float32 equivalence, production security, or Step 4.2
model-size claim is made.
