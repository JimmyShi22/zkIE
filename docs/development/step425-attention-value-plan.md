# Step 4.2.5: Attention × V

Status: in progress. Baseline: `5877cd7812a82fb82df7241625c61c07e16f537d`.

1. Determine and enforce operand and accumulator bounds before field arithmetic; use Q20 × Q24 → Q44 without requantization when supported.
2. Extend the single Block model with a reusable tensor batched matmul; bind and close the probability and fused-QKV V claims, preserving length and mask semantics.
3. Restrict component test interfaces to an opt-in test-support feature; retain standalone component tests.
4. Check bucket shapes and run focused tests, then workspace regression and real 60-token complete Model and independent verification. Document measurements, independent numerical comparisons, boundary checks and remaining limitations.

The 16-, 64- and 512-token buckets retain distinct token and head-dimension axes. Do not change other operators or include later operators in this step.
