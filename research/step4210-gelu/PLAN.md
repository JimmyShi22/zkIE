# Step 4.2.10 — GELU after c_fc

Base: 553a5cb7e33a651b27b70dc819a2e9615b17c7b2. Scope ends at GELU; no MLP output projection.

1. Confirm checkpoint activation and same-run native capture provenance.
2. Analyze signed nearest-even input conversion, table endpoints, global tail bounds and symmetry rounding. Compare Fin 10/12/14, Fout 12/14/16, cutoff 4/5/6/8 numerically; distinguish measured error from bounds.
3. Reuse general Tensor GELU/Lookup and integer relations; freeze instance configuration and authenticated table. Route c_fc output claims upstream; retain padding constraints.
4. Targeted component tests, then one final chosen real 60/T64 Model proof, independent verification, integer reference, negative controls, workspace regular tests and Release/fmt. Check T16/T512 basic support.
5. Report tested source, evidence hashes, actual cost and limitations. Fast-forward original PR using confirmed owner identity and release resources.

Current status: complete selected real-model acceptance on source 53b1eaceae.
Workspace 314 passed / 0 failed / 49 explicitly ignored; Release targets,
default production build, fmt, independent saved-proof verification and
T16/T512 basic checks passed. All 36 numerical candidates retained; only
Q12/Q14/C5 has full-model proof measurements. See VALIDATION.md and REPORT.md.
Delivery uses the original V2 branch; scope stops at GELU.
