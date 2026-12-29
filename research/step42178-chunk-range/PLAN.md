# Step 4.2.17.8 — scoped chunk range comparison

Base c1dca47980e004e7976bd7974b90ac9bd86f5e5f (.7 independently accepted/pushed).
Architecture and directory rules checked against the unchanged v1.6 Gist.

Export only the two requested existing Softmax range inputs from a real forward
Trace, internally: 37-bit remainder and25-bit tail, each2^22 values. Reconstruct
from the already observed bit tensors and verify exact shape/bit constraints.
Compare existing bit ranges with8/12/16-bit chunks using existing tagged LogUp
GKR, one reusable identity range table, partial-top valid prefix, exact affine
reconstruction, pre-registration/global stacking and final batch opening.
Record common input commitment costs separately from candidate auxiliaries.
No candidate is production-enabled before component evidence. If none clearly
benefits Prover, retain production and report; otherwise integrate and run one
complete L500/T512 cap26/17 with independent replay and final regression.

Completed: four real component comparisons, selected16-bit implementation with
retained endpoint bit proof; frozen435834be Workspace/fullModel/replay passed.
Report delivery is separate from executable source. No other operator promoted.
Manager release and remote PR head confirmation recorded at delivery.
