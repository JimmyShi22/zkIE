# Step 4.2.4.4: per-bucket execution and heterogeneous lookup

Status: scoped final verification completed; see REPORT.md for evidence and remaining limits. Baseline: 152001aed476a597ed706f8fca0f11e0a185c280.

The new requirement replaces v1.5 section 5.6 publication of all bucket commitments as one unit. The model definition and verifier remain unified; each approved bucket has its own execution commitment and only the selected bucket is initialized. The verifier chooses the smallest approved bucket from the trusted registry and request length; each commitment binds the model identity, graph, numeric configuration, weights and layout.

1. Implement independent bucket publication, request binding and tests for lazy initialization and wrong bucket or request.
2. Implement generic indexed LogUp with independent query and table domains, preserving index/value binding, table commitment, multiplicity consistency, padding and claim closure. Test N<M, N=M and N>M and negative cases.
3. Run targeted tests and the ordinary workspace suite; verify basic behavior in all three buckets. Run the real 60-token Model entry point, independent integer reference and independent verifier with the prescribed 16-thread PCS settings. Record actual domains, PCS counts, timings, memory, proof size and unverified items.
4. Update architecture and results, verify the tested source tree, push the existing PR branch by fast-forward, and release the coordinator lease.

## Native dimensions extension

Retain each DataNode at its own tensor shape for storage, commitments, openings
and range proofs. Implement reusable axis-mapped broadcast claim reduction,
including valid regions, masking, block layout and axis order. Apply it to
LayerNorm row witnesses, feature parameters and public constants; QKV bias;
Softmax row witnesses; and separately dimensioned EXP queries and table.
Only temporary prover-side expansion is permitted when necessary; expanded
copies should not acquire independent commitments without a documented reason.

The selected bucket must be the only initialized graph, backend and static
commitment set. The definition identity remains separate from per-bucket
approved execution commitments. Update the v1.5 architecture document and
repository documentation to replace the earlier all-bucket publication rule.

Acceptance remains one final, source-matched workspace regression and real
60-token model proof, reference comparison, independent verification and
negative controls. Measure native tensor/commitment domains, dimensions,
protocol counts, cost and initialization for each relevant operator. The
previous intermediate proof is not final acceptance.
