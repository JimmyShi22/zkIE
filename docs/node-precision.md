# Node precision and frozen numeric contracts

The model supplies complete, explicit instance settings; there is no
operator-type or model-level inheritance of a precision value. Graph's
`FrozenNodeConfigs::compile` checks and canonically orders per-instance
specifications. Graph compilation checks required instance coverage, relation versions and
input/output port agreement. The format rejects empty declarations, duplicate identifiers or
parameter names, invalid fixed widths, ranges outside their representation or
the centered field capacity. The resulting immutable bytes are included in the
approved numeric specification and therefore in ProofDAGId. Graph port
contracts separately carry static error budgets and conversions. A static
contract is not a proof that private runtime values lie in range.

The arithmetic Model supports an optional Add instance and a Mul instance.
Each has a typed input configuration; the multiplier also has an independently
configured weight representation. Inputs and weights are nonnegative and
bounded. The sum and product use exact integer operations; their scales and
conservative bounds are derived before construction. No implicit rounding or
rescaling is performed. An unsupported conversion is rejected. Compute,
Prove and Verify use the same model-owned configuration; their commitment and
request identities include it. The verifier must independently approve its
ProofDAGId. The test exercises two fixed-point settings, cross-configuration
rejection, unequal input/weight fractions and invalid configurations.

The reduced Block exposes separate LayerNorm, Q/K/V, projection, attention,
Softmax, GELU and residual instance settings. It currently accepts only its
reviewed Q8 instance values and table versions; any other value is an error,
not a promise of arbitrary precision support. At compilation its actual
low-level graph instances receive frozen input/output ranges and precisions
derived from the existing enforced relations and static propagation. Their
contracts, relation versions, table commitments and port budgets are bound to
the new ProofDAGId. Changing this canonical description changes the ID;
previous Block Proofs require the previously approved version to verify.

No automatic precision search, error-budget optimization, production-scale
bounds or native FP32 equivalence is implemented. Adding another supported
operator configuration requires implementing and proving its numerical and
conversion semantics, not only adding metadata.

## Step 4.1.4 implementation

Block static tensor scales now come from their owning instance. Compile-time
checks compare the connected instance ports and every shared scale consumer;
unsupported combinations return errors. Composite output scales are checked
against graph-derived bounds. The full per-instance high-level configuration
is encoded in versioned ProofDAGId rules as well as the low-level contracts.
The supported Block remains the fixed Q8 experiment; see the
[design and limits](../research/step414-architecture/DESIGN.md).

### Output Projection Q51 candidates

Step 4.2.6.1 binds either Q39×Q12 with a five-bit Euclidean floor or Q44×Q7
without dynamic rescaling as an explicit Node instance configuration. The
selected candidate and measured tradeoff are in the
[projection report](../research/step4261-projection/REPORT.md). Sample errors
are not proof bounds; the integer constraints and authenticated static
per-column bounds remain mandatory.

### Planning nonlinear output precision backwards

Choose each nonlinear output scale against its downstream products, sums,
static weights, and later alignment, using bounds guaranteed by the graph.
Generate lookup values directly at the chosen output scale, bind the table and
all budgets to the instance and DAG, and reject scales whose proven bounds do
not fit. The [Softmax experiment](../research/step4262-softmax-precision/DESIGN.md)
shows one such configuration; its captured-data errors do not establish a
worst-case quality guarantee.
