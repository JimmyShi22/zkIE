# Instance precision and execution boundary

The supported Block is still the fixed reduced Q8 experiment. Each of LN1,
LN2, Q, K, V, Attention, Softmax, the output projection, each residual, MLP
expansion, GELU and MLP contraction has its own typed model-side instance
configuration. The graph builder validates the configuration and the explicit
producer/consumer scale equations before building; unsupported precisions,
layouts, table settings and unproved conversions fail rather than being
silently ignored. Sharing one scale constant is allowed only after checking
every consumer requires the same scale. Sharing epsilon similarly checks both
LayerNorm variance scales.

Static tensor scale assignments use the owning instance: Q/K/V and MLP
weights and biases use their own Linear settings; gamma/beta use their own
LayerNorm settings; EXP and GELU table values use their owning settings;
Attention supplies its own square-root scale. Graph range propagation derives
intermediate scales from relation math, and each composite output is checked
against its own instance configuration. All instance fields are encoded
canonically into versioned rules and bound to ProofDAGId in addition to the
low-level node/port contracts, relation parameters and static commitments.
The version change intentionally requires approval of the new graph identity.

The implementation does not support arbitrary Block precision combinations.
Its fixed Q8 relations and tables implement the accepted configuration; any
different candidate must first gain actual matching computation, table and
proof relations. The arithmetic Model supplies independently tested alternative
fixed-point configurations. Metadata or a statistical error bound is not a
proof of an unsupported conversion.

A Block caches its already compiled plan, validated Compute program and static inputs after Commit. A
cache entry is reused only when the full frozen spec, all static commitment
roots and graph identity equal the previously validated entry; the request
input is still checked every time. A mismatch triggers the complete original
spec/roots check and graph compilation, and a verifier still requires its
independently approved graph identity. RequestKey continues binding the exact
input and static commitments. Proof and verification each obtain a cloned
immutable plan; no proof relation or transcript is replaced by a cache hit.

All public primitive Builder methods reject missing slots. Subtraction,
reduction, broadcast, permutation, maximum and Virtual relations now own their
range propagation, as Add and Mul did previously. Division, square root, EXP
and GELU retain the recorded common fallback. Experimental widths and table
implementations remain deliberately specialized, and the current Rc-based
graph is not a thread-safe scheduler or parallel implementation.

`numeric_bounds::infer` is the remaining fallback, not a complete registry of
operator-owned rules; callers needing the complete dispatch must use
`Plan::infer_numeric_bound`. Low-level port storage currently uses a fixed
62-bit width; per-node arbitrary total-width support is not claimed.
