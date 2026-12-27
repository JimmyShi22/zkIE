# Step 4.2.12 — second residual and complete Q12 Block

Status: integrated candidate; component RNE and real Commit/Inference reference checks passed. Full-model proof and final regression pending.
Baseline: 189feacca7f73a0acce6faadcaaf1d90ed212258.

## Confirmed semantic decision

The existing LN2 input conversion calls Conversion::checked_floor_down in
models/gpt2-124m-block/src/model/ln2.rs. Compute uses linked::compute and
proofs use linked::VirtualQuotientProof: this is signed Euclidean floor,
not nearest-even rounding. The requested shared Q12 input uses RNE instead.
Changing that conversion changes LN2 and downstream integer outputs. The
baseline source, saved proofs, references and reports remain unchanged.
Jimmy explicitly approved migration to RNE at 20:21 Taipei. Production will
use one RNE graph; the exact old floor baseline and evidence remain archived.

## Implementation and acceptance

1. Freeze instance conversion rules and derive shifts from source/target
   precision. Reuse generic Rescale and Add relations. Preserve the original
   floor implementation and its historical evidence.
2. Compute the first Q12 conversion once. Share its DataNode and witness
   between LN2 and residual skip; merge both consumers before upstream
   reduction. Add Q26-to-Q12 RNE after MLP projection and then Q12 addition.
3. Keep both projection and converted tensors virtual where supported;
   retain all necessary protocol auxiliaries. Classify actual PCS additions.
4. Check signed bounds, RNE half ties, zero, padding and overflow for each
   supported bucket; retain all existing security and numerical constraints.
5. At final executable source, run the actual Gpt2Block entrypoint for real
   60/T64 C/I/P/V, independent proof verification, independent integer
   reference, native full Block error analysis and required negative tests.
   Run T16/T512 basic Commit/Inference, workspace ordinary tests, Release
   target compilation and fmt. Do not label intermediate tests as acceptance.
6. Record exact tested commit/tree, manifests and raw logs; fast-forward the
   existing PR branch only after final checks, then release resources.

Only one Block is in scope; no multilayer execution or extra RNE optimization.

## Final acceptance

Completed at executable source 19c5aa9. See REPORT.md and VALIDATION.md for
actual runtime/build scope and limits; REPLAY.md for internal saved evidence.
Delivery adds documentation only. Stop at one complete Q12 Block for Review.
