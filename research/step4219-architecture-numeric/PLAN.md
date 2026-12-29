# Step 4.2.19 — Architecture cleanup and full-model numeric research

Status: both stages delivered independently; see REPORT.md and DELIVERY.md. Draft PR #57 remains unmerged.
Base: `961bddbcc2db3a623e300022acd3d975326a52ec` (upstream V2).
Branch: `step4219-architecture-numeric`; new Draft PR targets V2. PR #56 is closed history.
Architecture checked against Gist revision `652088e0d25cb87623e2688a5bf69d307acbcc7f`, workspace.md, directory-tree.txt and the development guide.

## 4.2.19.1 — Production organization only

1. Audit Block ownership, public entry/types, lifecycle, publication/serialization and research feature boundaries. Split by responsibility, retaining one Gpt2Block Model entry and unchanged interfaces, integers, protocol identifiers, Transcript, DAG identity and v39 wire format.
2. Move feature-gated research/legacy helpers out of lifecycle code. Rename/split whole-Block tests and update current scripts; preserve exact historical commands through documented compatibility entry points. Audit shared operators and reduced POC regression purpose without new functionality or protocol changes.
3. Extract reusable research utilities into research/common; retain historical source pins, results and documented reproduction paths. Update README, module documentation, workspace and tracked directory inventory. Prepare an append-only Gist clarification.
4. After manager grants exclusive resources: targeted checks, full regular Workspace tests, fmt and Release; one real Block0 L500/T512 WHIR90/17 cap26 PCS64 benchmark, other computation serial. Save proof and replay in an independent process, including an existing pre-refactor v39 proof. Compare identities, integer intermediates/output, Mask/Padding, proof metrics and necessary functional negative tests.
5. Report actual tested source and evidence, counts and unverified items. Compare .11 P68.41s/V1.566s/1,980,399B without interpreting a single timing as a robust speedup. Independently commit/push this stage before stage .2.

## 4.2.19.2 — Isolated numeric research only

1. Pin and inspect DeepProve GPT-2 quantization/rotation/RMSNorm transformation sources; cite provenance and distinguish mathematical transformations from quantization approximations. Implement independently using existing zkIE research utilities; do not copy/vendor reference code.
2. Reuse .18 saved real hidden states across 12 layers. Evaluate information-preserving native 768-dimensional orthogonal rotations and report scaling, ranges, quantiles, outliers and observed Q12 signed widths. No pad-and-truncate construction.
3. Analyze residual basis, LN affine/mean adaptation, QKV/projection weights, tied embedding/head and runtime requirements. Separate static capacity conditions from observed ranges. Test half-offset Floor integer-translation equivalence for Residual1 ordering, including negatives/ties and capacity, without production changes.
4. If observed range benefit warrants it, run complete 12-layer numeric FP32/original/rotated comparisons and report errors/Top1/TopK/widths; otherwise document lack of benefit. No new-scheme proof or production implementation.
5. Independently commit research code, aggregate data and report after .1. No raw weights/private inputs or large traces in Git. Both stages remain Draft pending Review.

## Execution and evidence isolation

Production refactoring and independent research may proceed concurrently in separate owned files/worktrees. Integration and delivery remain .1 then .2. No test-machine work before manager lease confirmation; renew if needed and obtain RELEASED at completion. Preserve all .11/.18 evidence. Use native Git SSH and JimmyShi22 author/committer, no force, no merge. Check architecture/physical module inventory again before each submission. Existing binding review is not replaced by engineering tests. Record failures, actual test scope and unavailable measurements rather than claiming acceptance.
