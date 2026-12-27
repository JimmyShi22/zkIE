# Step 4.2.10 — GELU after c_fc

Base: 553a5cb7e33a651b27b70dc819a2e9615b17c7b2. Scope ends at GELU; no MLP output projection.

1. Confirm checkpoint activation and same-run native capture provenance.
2. Analyze signed nearest-even input conversion, table endpoints, global tail bounds and symmetry rounding. Compare Fin 10/12/14, Fout 12/14/16, cutoff 4/5/6/8 numerically; distinguish measured error from bounds.
3. Reuse general Tensor GELU/Lookup and integer relations; freeze instance configuration and authenticated table. Route c_fc output claims upstream; retain padding constraints.
4. Targeted component tests, then one final chosen real 60/T64 Model proof, independent verification, integer reference, negative controls, workspace regular tests and Release/fmt. Check T16/T512 basic support.
5. Report tested source, evidence hashes, actual cost and limitations. Fast-forward original PR using confirmed owner identity and release resources.

Current status: resource grant obtained; baseline clean; checkpoint activation_function=gelu_new. Existing GELU is a fixed-Q8, 256-element research relation and cannot be used as-is for the requested tensor configurations.
