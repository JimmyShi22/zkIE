# Fixed WHIR parameter comparison
Baseline: 9b9b888c45762e11596141279f984f8d4463bbfe (PR #55).

Only the requested 32/10, 90/17, 128/20 pairs, real L60/T64, unchanged model
and numerical relations. Existing ModelParameters.security/pow are the single
instance configuration source. No parameter search, backend substitution,
security-level certification, or T512 experiment.

1. Check architecture, parameter propagation and identity binding.
2. Expose explicit pair selection in the existing real-model/replay test fixture.
   Audit every constructed backend (including derived dimensions) in research builds.
3. Run the actual Model entrypoint for 90/17 and 128/20. Preserve exact backend
   rejection diagnostics if a fixed pair is unsupported; do not adjust it.
4. Independently replay each saved successful proof; validate integer output and
   parameter binding. Reuse the unchanged 32/10 baseline and replay its old proof.
5. Report timings, counts, bytes, memory, integer equality, source pins, manifests,
   and any unfinished scope. Review directory placement before normal PR update.

The configured targets are library inputs, not measured or certified security
of the complete proof system. This work checks execution and interoperability.

Completed:90/17 full Model, controls and independent replay;32/10 baseline reused and old proof replayed.128/20 rejected at initialization without parameter adjustment. Relevant PCS test, Release/default build and fmt completed; regular fixture target has21 ignored cases (not runtime coverage). Final report records unavailable128/20 results. No architecture rule or private design edit was needed.
