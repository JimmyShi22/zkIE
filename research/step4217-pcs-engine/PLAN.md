# Step 4.2.17 — PCS Engine and WHIR batch opening

Base: bfb833713e2dfbc8e4ea9777f3163c6e17dfa48d (merged PR #55).
Design: architecture v1.6 revision 04ad87cb3e39c90b4e928de01725fd3fbb763616.

The accepted independently committed token buckets remain unchanged. The inherited
cross-bucket publication text is not adopted. No new Node method, scheduler,
operator parallelism, numerical change or security-parameter change is planned.

1. Inspect directory responsibilities and existing transcript/opening boundaries.
2. Adapt the installed WHIR prescribed-point API for checked heterogeneous
   stacking, multiple columns and multiple local evaluation points.
3. Add request-scoped Engine registration, deterministic sealing, immutable
   shared data, expected-claim collection and complete batch verification.
4. Integrate through existing contexts, preserving all challenge dependencies.
   Any transcript/encoding changes require explicit version binding; openings
   consumed by later challenges cannot silently move to finalization.
5. Test branching, repeated points, conflicting claims, heterogeneous shapes,
   late registration, request isolation and malformed/missing batch obligations.
6. Freeze executable source, run Workspace regression and four complete real
   model/replay cases: T64/T512, 32/10 and 90/17, PCS64, other compute serial.
7. Record actual counts, timings, output comparison, directory audit, source and
   evidence hashes; push the new PR, append Gist results and return resources.

Status: native heterogeneous/multipoint adapter and Engine registry/runtime
implemented. Six Engine component tests and an intermediate real T64 Model run
passed. Intermediate source-binding failure was corrected without content-based
deduplication. Final frozen-source Workspace tests, four Model runs and independent
replays are next. Results below will be recorded only after actual completion.
