# Step 4.2.1 structure alignment

Baseline: 358fda077d68e35afbc72cd77cb18d6a5aad30c9. This task changes organization only.

1. Audit the current Core, Graph, Engine and Model modules against the workspace architecture; retain graph-dependent adapters in Graph.
2. Move modules to responsibility-based locations and unify the configurable LayerNorm entry point without changing numeric computation, protocol behavior, transcript labels, claim routing, proof encoding or DAG identity.
3. Update architecture and developer documentation, directory inventory and historical reproduction references.
4. Compile the complete workspace in Debug and Release, run focused tests, and verify the previously saved 64-token proof with the resulting verifier. Record the original proof digest and DAG ID. Historical long-running regressions are outside this task.

Result: source reorganization and the focused acceptance checks are recorded in [RESULTS.md](RESULTS.md). The original 64-token proof was independently verified; wider historical compatibility and old long tests were not rerun. Further Graph/Engine execution-interface redesign is deferred.
