# Step 4.2.1: tensor LayerNorm and batching

Baseline: 919c6e014b0090f06d1304892f15211422fd037e. Preserve the established Q12 integer relations, native input fixture, static parameter binding, range guarantees and claim closure. The target is a reusable tensor-level LayerNorm relation with X, row A/B, gamma, beta and Y as its external data, using a bounded number of genuinely tensor-sized protocol invocations as token count grows. A wrapper around per-chunk proofs is not acceptance.

Proceed from variable-shape core protocols and graph data routing to tensor layout and LayerNorm composition; retain independent row witnesses and prove all floor remainders, ranges and no-wrap conditions. Evaluate range-evidence reuse only when the verifier can authenticate the exact upstream statement. Batch compatible relations without weakening transcript binding. Unify model entry points and repair release workspace test compilation.

Final acceptance: release workspace compilation and affected protocol/negative tests; real 2/16/32/64-token Q12 Model Commit, Inference, Prove and Verify, saved proof verification in a separate process, output/reference agreement, witness/commitment/rounding/range tampering rejection, and resource measurements. Report logical nodes, actual subproofs, ranges, commitments, openings and internal protocol timings; compare baseline under the same hardware, release mode and security parameters. Report 512-token extrapolation separately from measured results. Preserve historical evidence and mark any missing acceptance explicitly.

## Review checkpoint

The real 2/16/32/64-token Release Model runs, focused regression, boundary negatives and 64-token fresh-process verification are recorded in RESULTS.md. The five internal proofs and the outer logical graph are stable across those sizes. The 512-token shape is defined but has not been proved at that size. Further compacting A/B commitments and reducing bit-plane openings are follow-up opportunities; do not proceed to another operator before review.
