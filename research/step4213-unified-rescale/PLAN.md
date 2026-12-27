# Step 4.2.13 — unified lightweight rescale

Base: 5e0e6d57e42eaa8dfe9c6b05d4fc11761655875e.
Status: implementation and final selected-configuration acceptance complete. Source 486b11a8 passed real60/T64 C/I/P/V, independent verification, 41 proof mutations, 318 ordinary tests (0 failed, 51 explicit ignores), T16/T512 basics, Debug/Release targets and fmt. Half-offset remains default; Floor is an available Core policy. Report/attribution are finalized; delivery uses normal V2 fast-forward and manager release.

Use one constant-offset Euclidean division relation:
X + B = 2^s Y + R, 0 <= R < 2^s.
Floor uses B=0. Nearest-up uses B=2^(s-1); signed half ties go toward
positive infinity, deliberately distinct from previous nearest-even.
Exact identity/upscale remains affine with no new range proof.
Offset, ranges and precision must be frozen and bound before proving.

Migration scope:
- shared Q51->Q12 before LN2 / second residual;
- MLP Q26->Q12;
- shifted Softmax score Q51->EXP input;
- GELU Q24->grid input, preserving signed quotient bit reuse;
- LayerNorm normalization and affine multiplication requantization.
Keep mathematical mean, integer root, inverse division and static table
quantization unchanged. Audit other constant-floor call sites separately.

Sequence: preserve RNE replay; inspect external code with pinned citations;
independent integer RNE/floor/nearest-up comparison; implement Core relation
and Graph adapters, migrate callers with instance configuration; targeted
boundary/configuration/claim regression; freeze final source, one selected
real60/T64 complete Block proof and independent verification, T16/T512 basic
checks, Workspace ordinary tests, Release targets and fmt; report actual
metrics and replay manifest; normal fast-forward original V2 and release.

No extra parallelism, multilayer model, remote branch or merge. Preserve all
necessary integer bounds, witness binding, ranges and security parameters.
