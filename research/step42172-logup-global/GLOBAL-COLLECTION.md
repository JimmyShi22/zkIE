# Publication and request-wide PCS collection

This is the Step 4.2.17.2 implementation description; measured acceptance is recorded separately in REPORT.md.

## Ownership and order

Core owns the generic fraction-tree relation, integer witness columns and native bit recipes, WHIR views, and the runtime adapter. Graph assigns relation roles and captures challenge-independent integer columns during the existing Compute traversal. Engine owns the logical registry, collection/seal barrier, physical groups, evaluation receipts and final native batch openings. The Block composes its existing components; Node compute/prove/verify signatures and the serial operator schedule are unchanged.

The formal path first consumes the saved forward trace. It registers LN protocol columns and native A/B ranges, configured Rescale remainder/quotient bits, Q/K/V range bits, GELU columns/ranges/multiplicity, and Softmax native C decomposition, clipped conversion columns/ranges/endpoint bits, EXP output/multiplicity and native normalization ranges. Registration checks shape, representation and value conflicts, but does not commit. Bit/count material is deterministic protocol preparation, not a second model inference.

Engine seals all registered compatible dynamic sources before reverse claim reduction. Sources sort by backend compatibility key, native size, then canonical logical ID; the instance cap bounds aggregate physical groups, not a larger native tensor. The manifest records each logical member and native representation. Its digest is bound before relation challenges. Verification checks manifest shape/order/request namespace/capacity, uses the native views declared by the relations, and independently reconstructs all evaluation receipts. Final native WHIR batches must authenticate that complete ledger before acceptance. Missing or conflicting requests are not discarded.

Each relation still binds its original root and messages at its existing challenge boundary. The global digest is an additional pre-challenge binding, not permission to remove relation bindings. Global sealing and context creation are mutually exclusive. Concurrent registration is supported, but callers must reach the seal barrier; a concurrent registration during sealing is rejected rather than included nondeterministically. Expensive backend work does not hold the collection metadata lock. No automatic DAG scheduler or operator parallelism is added.

## Identities and publication

IDs comprise a namespace, logical source owner, slot and part. Source encodings include the frozen graph/instance role or request-bound relation role; values are only conflict-checked, never used to merge unrelated sources. Identical bytes under different logical roles remain distinct views.

Static LN parameters, linear weights/biases and EXP/GELU tables use a separate publication namespace and registry, globally sealed once for the selected bucket. Published views and ProverData are reused by requests. The verifier reconstructs the approved static publication from the supplied model parameters once, checks the expected bucket identity, then borrows those views. Parameter/identity mismatch is rejected before constructing a different backend. Static roots are never merged with request-local witnesses or another bucket.

Static grouping changes roots and therefore model/DAG identities; it is not compatible with the old inverse proof wire. The numerical tensor contents are unchanged. Execution pool sharing remains independent of precision, while the physical grouping policy is explicitly bound because it changes committed layouts.

## LogUp dependency boundary

Multiplicity is derived from the already fixed index tensor and registered before the pair-compression and shift challenges. It is authenticated by the table-side GKR terminal claim; merely trusting the prover's frequency calculation is insufficient. Query and table denominator arrays are challenge-dependent transient field vectors. Their fraction-tree layers are virtual and reduce to original index/value/table/count/flag roots. They add no post-challenge PCS commitments. Root denominators are required nonzero and both numerator/denominator claims are checked; see DESIGN.md.

The formal path is expected to have one dynamic seal and no late named sources. Actual counters, remaining unregistered historical paths, and per-group layouts must be reported from the final runs. This does not claim all historical standalone graph adapters have been migrated, nor that every polynomial can fit into one physical root.

## Memory and limits

Registry source buffers are consumed by physical commitment; ProverData and view handles share their underlying allocation. A native single-view lookup no longer builds a temporary vector of every sibling view. Forward traces retain integer columns required for preparation; they do not retain GKR layer commitments. Some relation code still recomputes inexpensive protocol integer columns and creates scalar encodings, and backend batch opening can require a real clone when other owners remain. Report these costs and normal/negative-control peaks separately; reduced C/O counts do not imply reduced peak memory.

Component grouping benchmarks use the actual Model forward trace, one fixed native evaluation point per registered logical polynomial and a complete independent batch verification. They measure collection/commit/opening cost and layout, not complete model proving time. The final four Model runs remain the acceptance gate.

## Catalogue identity and digest cache

A ProverData handle returned by the logical registry carries its source owner/part as prover-only metadata. Range preparation resolves that explicit identity; it does not reverse-search equal commitment bytes. Equal zero tensors can produce identical physical roots while belonging to distinct logical sources. The registry keeps those sources separate and checks same-source conflicts. The range relation still checks the expected root against its data handle and proves the original recomposition/Boolean/terminal obligations. The metadata is not a replacement for authenticated values.

The immutable manifest digest is cached between seals. Its bytes are exactly the SHA-256 of the existing manifest encoding, namespace and domain tag; no transcript field is removed. A successful new seal or verifier manifest installation invalidates the cache. Regression tests check the exact uncached encoding and invalidation, and distinct logical owners with identical physical root bytes.

The first complete candidate exposed two late Tail High bit registrations at T512/cap20 and repeated manifest encoding at each Context. Its four-case data remain separately archived and summarized in `candidate3115-model-results.csv`; those numbers are not the final source's acceptance. Final metrics must demonstrate whether these corrections remove the late registrations and the observed cost regression.
