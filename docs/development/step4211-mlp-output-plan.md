# Step 4.2.11 — MLP output projection
Base: 9668636475b676a32739eccbbf12f7af5f43196c.

- Implemented real Block0 c_proj Q14 × Q12 + aligned Q12 bias → Q26.
- Reused the generic Linear/Direct Claim, native static parameters and GELU virtual output reduction.
- Derived capacity from scheme A normalization, exact static weights and frozen GELU bounds; no precision reduction, rescale or relaxed constraints.
- Preserved GELU integers, half-table and RNE bit reuse.
- Fixed shape-derived Linear backend capacity for T512; retained the intermediate failure evidence.
- Final real60/T64 C/I/P/V, independent saved-proof verification, 49152 integer outputs and 196608 unchanged GELU values passed.
- T16/L16 and T512/L65 Commit/Inference, prefix/padding and capacity checks passed; no full proofs for those buckets.
- Workspace ordinary runtime: 317 passed, 0 failed, 50 explicit ignored, 904.03s.
- Release/default/fmt and delivery status are recorded in the final validation report.
- Stops before the second residual; no new optimization scope.

See ../../research/step4211-mlp-output/REPORT.md and VALIDATION.md.
