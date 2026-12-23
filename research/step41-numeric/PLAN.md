# Phase I plan update

| Stage | Model / acceptance | Status |
| --- | --- | --- |
| Step 3 | Prior v1.3 research candidate; preserve existing experiments | Previously submitted, pending review |
| Step 4.1 | Single reduced GPT-2 block with fixed-point integer execution, generic graph and full Commit / Inference / Prove / Verify | Experimental complete Model candidate: Commit, Inference, Prove and Verify, serialized proof verification, and specified Model negative assertions passed. The linked-table graph matches an independent integer replay for 20 seeds and has a separate-process saved-proof verification. Targeted graph tests cover claim routing, merging and a uniform-guard inactive edge. Final regression passed (114 framework and 50 model-package tests); Jimmy review remains open; limitations and evidence are in research/step41-full-block/RESULTS.md. |
| Step 4.1.1 | Refactor experimental models and graph into reusable crates without changing proven integer semantics | Candidate: complete workspace regression (177 passed), isolated four-phase remeasurement, saved-proof verification and integer replay passed; final-tree rerun and Jimmy review required. |
| Step 4.2 | Real GPT-2 weights, sizes and inputs; systematic calibration and optimization | Not started |

No EXP precision-comparison experiment in this checkpoint. A sample passing
does not establish that every input in the declared experimental domain is
provable; nonlinear component ranges and the static interval analysis require
continued review. The fixed research backend uses experimental 32-bit
parameters and makes no production-security claim.
