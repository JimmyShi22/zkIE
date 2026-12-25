# Native tensor dimensions and independent bucket execution

The GPT-2 prefix declares capacities [16, 64, 512]. Request length L selects
the smallest capacity T containing it; 0 and lengths above 512 are rejected.
The head dimension remains 64 independently of T. Shape and valid-region rules
belong to DataNodes; ports reference those specifications.

A model-definition identity is separate from a bucket execution commitment.
A verifier-owned ApprovedBuckets registry maps approved capacities to their
commitments. model::block::Gpt2Block builds only the selected graph and backends.
Each bucket commitment binds the model definition, bucket, DAG identity and
encoded static commitments. The verifier independently selects from L and the
trusted registry. Request keys also bind L, input and configuration; witness
contexts cannot be substituted across requests. Earlier all-bucket publication
and its cross-bucket expansion links are historical, not the current policy.

For each DataNode, storage and PCS domains follow its own tensor dimensions,
with only required power-of-two and backend-minimum padding. The current WHIR
backend requires at least five variables. Tensor operations use explicit
axis mappings for complete broadcast claims. Rectangular zero-padding in an
affine relation is represented by verifier-evaluated indicators on axes
disjoint from the source mapping. Arbitrary masks sharing source axes require
their own constrained relation; multiplying MLE evaluations is not generally
valid. Public constants are verifier-owned terminals without commitments.

LayerNorm commits A/B per row, gamma/beta per feature chunk, and authenticates
their broadcasts directly. Its epsilon, one, lower threshold and target are
public constants. Linear's bias is committed per feature chunk and its
broadcast is tied to output claims; the private natural-output path retains
direct claim reduction. Softmax C stays in its row domain and is bound through
the native broadcast affine relation. Indexed EXP lookup uses separate query
and table backends: query index and value retain the query domain, while table
and multiplicity use the table domain. Its caller must authenticate roots and
constrain legal indices and padding.

The heterogeneous lookup and native broadcast encodings have new protocol
domains; the affected graph identities and proof formats are versioned.
No compatibility with earlier proof bytes is implied. Protocol functions are
components: callers must supply authenticated roots, request bindings, range
and mask constraints, and close the resulting claims.

Core owns generic PCS, lookup and tensor relations; Graph owns DataNode, port
bindings, constraints and operator composition; Engine owns generic resource,
request and trusted-registry management; Models define configuration and graph
composition. See the Step 4.2.4.4 report for actual tests and their limits.

Core places reusable axis mapping in `protocols/tensor/axis_map.rs`; broadcast, bit view, projection and repeated-prefix relations are separate protocol modules. Graph uses a native terminal for committed data and a Broadcast OpNode for mapped claim routing. BroadcastBit, BroadcastSum and repeated-prefix binding retain their distinct relations and existing encoding.
