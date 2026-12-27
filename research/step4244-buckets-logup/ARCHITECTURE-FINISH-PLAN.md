# Step 4.2.4.4 architecture closeout plan

Status: scoped regression complete; see ARCHITECTURE-FINISH-REPORT.md. Baseline: d987565cadf52fce33026f604d2523f4c87b60ea. Structure-only cleanup; preserve integer mathematics, Transcript domains, proof format, DAG IDs, execution configuration and constraints.

1. Consolidate the actual independent-bucket Model lifecycle in model/block.rs; move parameters into config/parameters.rs and model-specific identity/commitment binding to model/publication.rs. Preserve the public Model entry and serialized formats. Earlier operator-level tests use their component interfaces.
2. Remove obsolete all-bucket publication structures only after a workspace reference audit; retain static-set identities and approved per-bucket registry.
3. Rename the native terminal and broadcast OpNode by responsibility. Review bit broadcast, broadcast sum and repeated-prefix adapters independently; retain distinct relations when they carry different semantics.
4. Extract generic axis mapping into Core tensor/axis_map.rs; use short tensor module names. Keep byte-level protocol bindings unchanged.
5. Update the architecture rules, directory inventory, plan and v1.5 design. At the frozen source commit run formatting, Debug/Release test target compilation, ordinary workspace tests, real 60-to-64-token Model and independent saved-proof verification, reference and negative controls. Cross-verify the prior saved proof and publication; compare identities, bytes, timing and comparable process memory with d987565. Record any limitations.
