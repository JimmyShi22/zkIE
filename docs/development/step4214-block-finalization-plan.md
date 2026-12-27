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

Status: baseline and architecture read; implementation in progress. No new acceptance claimed.

Implementation checkpoint: explicit policies and definition binding; Floor LN;
flat Block ownership with borrowed execution views; no repeated verifier subtree
construction; Block timing ownership; Core Witness slices; actual residual input
configuration; explicit layer publication identity; old RNE research namespace.
Mixed offline oracle and same-coordinate four-strategy comparison are saved.
Final full Model/workspace/replay acceptance is pending source freeze.
