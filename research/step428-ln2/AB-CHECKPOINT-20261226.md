> Historical checkpoint: the later same-source A/B/D comparisons and current status are in [ABD-REPORT.md](ABD-REPORT.md); statements below about D not yet being integrated describe the earlier checkpoint.

# Step 4.2.8: A and B checkpoints; C offline only

A remains the default. Its accepted executable source, complete report and
evidence are recorded in REPORT.md. B is an explicitly selected experimental
instance; it is not a bit-exact replacement for A and permits multiple legal
solutions under its stated normalization bound. Its mathematical conditions
and conditional output bound are in FUSED-CHECKPOINT.md.

On executable source commit 57cc126dc8fc6add916ac6cecfeda8a8bb7b94ea,
tree 1ae5bc8f5ebb51ccf986137c8c7df6095fefe305, the actual Gpt2Block
60-token/T64 real-weight candidate ran once in Release with 16 PCS threads,
other execution serial, research security 32/10:

| Metric | A recorded baseline | B first candidate |
|---|---:|---:|
| Commit | 0.482520 s | 0.484102 s |
| Inference | 0.352391 s | 0.361225 s |
| Prove | 27.411249 s | 34.027027 s |
| Verify | 1.074704 s | 1.282414 s |
| LN2 and associated conversion / fused relation prove | 6.924630 s | 13.375794 s |
| Proof bytes | 14,428,220 | 20,031,800 |
| Prove PCS commitments / openings | 405 / 655 | 571 / 887 |
| Process peak RSS | 983,268 KiB | 839,576 KiB |

The measurement includes the full model; per-relation timing counters are
nested and cannot be summed. B commits three temporary input chunks and three
temporary output chunks and uses request-bound openings to connect them to the
upstream and public output; these are not zero-cost virtual terminals.
The B output matched the independent integer reference at all 49,152 entries,
including padding. An independently launched verifier accepted the saved B
proof. The run reports invalid outputs, request bindings, A/D roots, missing
bridges/graph, invalid merge, upstream inputs and existing model negatives
rejected. The B sample's prior native FP32 max/mean/P99/P99.9 absolute error
was 0.00225759 / 0.000327619 / 0.00112298 / 0.00142526. These are observed
sample errors, not a worst-case guarantee.

B artifacts (SHA256): proof
c804a8e666502ffa4089d42cceba031c05749f02ff9ee17f22fc51617d09e339;
model log 420acd492da09eeb1c597e62320693ae34dd2eb4e1493daa587581306fdbd58b;
independent log f8dec53a455e6bef1844be0233de28e84c6000ed09e405efb2f313e5d1a85f9f.
The old A proof was independently verified with the candidate verifier.
B still needs the final workspace regression and final-source validation after
all selected changes; this first run is not the final acceptance.

C was investigated only as an offline exact integer reference before the
instruction to replace it with D. It uses the unrounded mean for the variance:
if sum(X)=N*A+RA, then N*sum((X-mu)^2)=N*sum((X-A)^2)-RA^2.
Its strict adjacent-square test determines one positive integer D whenever the
stated bounds hold. Its independent 60-row calculation produced exactly the
same D and output as the B numeric reference on those samples, not a universal
equivalence. It is not a C proof, an implementation in the Model, or a
validated multi-limb protocol. The reference and data are retained for research.

D has not yet been implemented or accepted. Its numerical, capacity, proof and
full-model results must be reported independently; no performance conclusion
is implied by the B and C numbers.
