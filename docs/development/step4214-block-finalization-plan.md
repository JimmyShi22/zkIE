# Step 4.2.14 — single Block finalization
Baseline: 5ba9a7c9ffa54186846ff218bdead13085655b6a.

## Scope and acceptance
- Freeze explicit per-instance rounding: LN normalization/affine Floor; external conversions, Softmax and GELU nearest with ties toward positive infinity. Preserve mathematical Floor and static table quantization.
- Bind every effective policy to model and graph identities; test incompatible configuration rejection.
- Check implied numerator ranges, preserve integer and centered-field bounds.
- Flatten component ownership into the unique Block entry; centralize timings and remove redundant witness storage.
- Audit virtual/public/shared claims and retained PCS; document strict Block I/O contracts separately from observed values.
- Preserve prior RNE, uniform Floor and half-offset evidence. Compute only the new mixed offline comparison and frozen-input attribution.
- After source freeze: real60/T64 full Model, saved-proof independent process, integer reference and negative controls; workspace ordinary runtime tests, fmt, Debug/Release targets, T16/T512 basic checks. No full proofs for intermediate candidates.
- Final report must identify tested source, actual coverage, retained costs, replay manifest and limitations. Native fast-forward update of existing V2 only; release resources and wait for review.

Status: implemented and verified on frozen source e8eaeb7e894728f211111d929a71f6df13f3b8bc. Real60/T64 complete Model, separate saved-proof verification, integer references, controls, ordinary Workspace runtime, Debug/Release targets, fmt and T16/T512 basics passed. Final report/evidence commit follows; no new executable changes after acceptance. See research/step4214-block-finalization/REPORT.md and VALIDATION.md. Delivery receipt records remote head and resource release. No multilayer execution; output/input range incompatibility remains a documented future decision.
