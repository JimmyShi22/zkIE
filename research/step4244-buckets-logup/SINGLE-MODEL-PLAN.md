# Single Block Model lifecycle

Status: scoped final regression completed; see SINGLE-MODEL-REPORT.md. Baseline: 70bffd08f0cba392176ecea269f90d61393c25c5. Preserve mathematics, proof constraints, Transcript, serialization, precision and backend settings.

1. Move public request, result and statement types to the Block entry and remove external dependencies on stage modules.
2. Replace phase-level Model implementations and nested Model lifecycles with internal graph/compute/proof components. Gpt2Block alone owns the public Model lifecycle and the request-bound witness context; preserve direct Claim routing, cached witness data and approved bucket verification.
3. Retain independent phase tests through explicitly test-only component interfaces, without phase-level public Model implementations. Audit trait implementations and imports.
4. Run targeted tests, then one clean final-source workspace regression, real T64 Model, fresh-process verification and original saved-proof cross-check. Compare DAG, proof/publication bytes, timings and peak memory against the baseline.
5. Record architecture, directory, evidence and limitations; update the existing v1.5 design and fast-forward the existing PR after review of the remote head.
