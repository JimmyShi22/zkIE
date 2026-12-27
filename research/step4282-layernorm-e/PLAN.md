# Step 4.2.8.2 — LayerNorm E

Baseline: 630864a98bf7973c6384883235cf49a7390686e0. A stays the default;
D and its results remain intact. E is an experimental, separately identified
bounded-relation candidate, not a proof of identical deterministic execution.

1. Establish fixed per-instance completeness and arbitrary-witness error bounds,
   integer encoding, field-capacity checks, and explicit assumptions.
2. Only if the configured quality budget and arithmetic conditions are met,
   implement a shared tensor LayerNorm relation and bind its complete frozen
   parameters and version to the model commitment and ProofDAGId.
3. Check both mean and square-sum constraints, positive B, remainder, epsilon,
   witnesses, input linkage, padding and claim closure; test boundary and invalid
   cases. Preserve A/D and prior evidence.
4. Finally exercise the real 60-token block via Gpt2Block, independent integer
   reference and independent verifier, targeted negative controls, workspace
   regression, and single-comparison PCS/latency/memory metrics. Record tested
   source, full command and evidence hashes; distinguish results from estimates.

All proof construction and acceptance are pending. Numerical samples alone do
not establish the error budget, completeness, or the integer proof relation.

Status: the mathematical boundary and reproducible numerical checks are complete
for review. Per the project decision, implementation and full-model acceptance
are not being pursued in this round. A remains the default and D is retained.
