# Step 4.1.2 implementation and limits

The protocol modules in Core are independent of Graph and model crates. The
opening boundary is caller-owned. Graph's DataNode adapter retains its existing
Static/Dynamic roles and opening audit. The affine and pointwise product
implementations share one implementation across the 256- and 512-row variants:
the variants retain their original challenge labels, dimensions and proof
field order. Range/bit decomposition, reusable Boolean proof, dot product, row projection and
multipoint reduction have separate Core implementations. The multipoint
protocol returns a pending evaluation; Graph must still route or authenticate it.

Graph retains the integer range interpretation, operator-specific witnesses,
lookup/rounding/division compositions, DataNode roots and Claim routing. The
individual composable operator and data-node files are Rust modules, with
internal proof types scoped to the parent module. State, plan, dispatch adapters
and serialization still use a shared module scope; these are remaining
engineering work, not evidence of a general graph plugin ABI.

Engine provides a strategy interface for a graph-defined executable program.
Its default sequential scheduler performs the same validated traversal; callers
may supply another strategy, which must preserve graph dependencies and error
handling. This change does not implement parallel scheduling, GPU execution or
a memory optimizer. Witness lifetimes and request matching remain in Engine.

The complete reduced block and POC tests live with their owning model crates;
the former entry points forward to the same tests and examples for reproducible
historical commands. This intentionally makes the workspace run some tests
twice. Historical native/Hint experiments remain in their research crate.

The legacy attention, two-query and linear-lookup POCs still use their original
operator-specific proof orchestration. Their opening-coverage audit is shared
in Graph but checks only that an operator opened a given root. It does not
establish per-claim closure and must not be presented as the complete claim
mechanism used by the composable block. Migrating those POCs to the composable
claim router would change their accepted proof graph and requires separate
versioning and acceptance. No weakening of their current checks is intended.

All configurations remain experimental. The full block uses fixed reduced Q8
dimensions and 32-bit research security; the result does not establish native
FP32 equivalence, production security or a general bound for alternate shapes.

The extracted protocols retain their existing WHIR/Goldilocks-specific types.
They are usable without Graph, but are not yet a backend-generic PCS protocol
API. The Engine's native-Hint execution helpers are retained only for legacy
research; deterministic Models use request-bound integer contexts.

The standalone Boolean primitive requires the caller to domain-separate and
bind the statement and commitment; the existing range protocol retains its
original transcript domain and opening order.

Engine also supplies generic node timing and a deterministic Model benchmark.
The caller passes a separately configured, approved verifier and its expected
statement; the benchmark supplies a matching request-bound context. A Model
may still recompute inside Prove, so that interval is named proving_with_context.
The block owns its per-instance event buffer. The current graph uses Rc-based
relations; the scheduler interface alone does not make it thread-safe or GPU-ready.
