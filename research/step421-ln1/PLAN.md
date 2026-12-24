# Step 4.2.1: real GPT-2 124M Block 0 LN1

Baseline e5564069ffcccd4afcdce42ccdc36abc384503a4. Scope: first LayerNorm only, 2 tokens x 768 dimensions, native captured hidden states and pretrained gamma, beta and epsilon. Preserve the reduced Block regression baseline.

The sole current arithmetic scheme uses Euclidean floor mean, squared-deviation sum, floor square root, max(R+1,L_min), floor reciprocal-scale division and floor normalization, with explicit affine rescaling. A and B are separately committed dynamic data for each row. Static node configuration binds L_min, T, K, E and every scale.

1. Establish reproducible real weights and same-run native captures with source and hashes; keep calibration and validation separate.
2. Specify scales, integer remainders, positive max branch and no-wrap domains. Check all intermediate bounds; measurements are not proof bounds.
3. Implement reusable constrained relations and a separate Model, with per-row dynamic A/B commitments and all output claims routed to the correct row. Integer Compute generates the witness; no native hints in inference.
4. Compare to independent integer reference and original FP32, reporting long tails and restrictions.
5. Run complete Model Commit, Inference, Prove and Verify at 2x768, negative tests, saved-proof independent process, node timing, proof size, memory, and source Workspace regression, followed by a final-tree test-target compile check.
6. Publish evidence and unresolved limitations, release resources, and wait for review. No later operators or merge.

The real two-token Model, bounded floor component, shared A/B commitments, independent numeric comparisons, committed-source benchmark, saved-proof fresh-process verification and source Workspace regression have completed. The final documentation-only tree is subject to a workspace test-target compile check and independent saved-proof verification before delivery; the duplicate runtime regression was stopped as instructed. Q8 is the only proved configuration; wider settings are offline experiments. Stop for review after delivery; do not advance to another operator.

## Regression strategy for subsequent operator work

Prioritize the real GPT-2 model and shared framework. For each operator, run the new functionality, directly affected Core/Graph/Engine protocol tests and security negative controls. Compile the whole workspace; do not routinely rerun historical reduced-Block end-to-end proofs, the entire Graph suite or old Softmax long tests. Run full historical regression at milestone acceptance or when changes to shared protocols require it. Old models supervise generality and regression coverage; do not add model-specific framework logic for them or let them block development of the new model. Once the new model provides sufficient coverage, evaluate retiring redundant old tests. Record exactly what ran and what did not. See `../../docs/testing-strategy.md`.
