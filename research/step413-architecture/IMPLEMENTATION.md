# Step 4.1.3 implementation and scope

Historical native-Hint execution, LegacyModel, opening-only POCs and their
compatibility crate and early all-active coverage-only checker have been removed. Their research reports remain at their
historical revisions. Representative Core/Graph/Engine relation fixtures were
moved into the owning crates. Only terminal inputs may now be supplied to
composable Compute; attempted intermediate injection is rejected.

Add and Mul now own their range inference, dispatched through the relation
instance. Other relations retain an explicit shared fallback.

Graph exposes checked immutable instance-configuration records, canonicalized
by instance and parameter name. The compiler checks node coverage, relation
versions and all connected numeric ports, and rejects unsupported conversions.
Relation descriptor v2 always includes instance parameters, including when
claim merging and conditional edges are both disabled.
The arithmetic Model constructs records for
its actual Add and Mul instances; the effective input/weight/output scales,
ranges and relation names are included in the numeric identity. Its
independently configured input and weight binary fractions are exact:
addition preserves input scale, multiplication produces the sum of input and
weight fractional widths. Bounded public inputs and registered weights are
checked; no implicit rescaling, saturation or rounding is claimed.

The Block exposes typed settings for its high-level node instances, accepts
only the supported reduced Q8 configuration, and freezes effective ports and
ranges for every low-level graph instance into its numeric rules. Version
`per-node-config-v1` changes ProofDAGId from the Step 4.1.2 identity even
though the supported integer computation is unchanged. The previous proof is
not accepted by the new approved identity; use the earlier version for it.
Declarations and sample bounds are not substitutes for runtime constraints.

The Engine invokes ordinary and observed graph execution through the same
replaceable scheduling interface; the Model chooses a strategy, with the
sequential strategy as the convenience constructor. The current graph
relations use `Rc`, so replacing a scheduler does not by itself create a
thread-safe, parallel, GPU or distributed engine.

Range, Boolean and multipoint components use validated multilinear shapes.
Their 256-lane transcript domains remain unchanged; other sizes use explicit
new dimensions and domain versions. Other protocol adapters may remain
specialized to their original lengths. The Core protocol boundary still uses
WHIR/Goldilocks types. Graph's composable state, execution, plan and
serialization use Rust modules rather than textual include. Reusable builders
still support a limited selection of packed layouts; unsupported Linear
dimensions return an error. Broadcast, reduction and bit-permutation builders reject invalid bit positions, permutations and unknown input slots. Low-level arithmetic and square-root builder methods still assume valid existing slots; callers must validate graph references before invoking them. Extending relations, layouts or precision settings
requires actual compatible computation and proof implementations.

This is a reduced research model with experimental security settings. It does
not establish native FP32 equivalence, production security, a formal security
audit, full GPU-readiness, real GPT-2 support or general arbitrary-precision
operators.
