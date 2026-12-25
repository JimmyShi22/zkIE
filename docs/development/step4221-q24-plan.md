# Step 4.2.2.1: delayed requantization

Baseline: a0261696cead45377901af7da6a5a9daf049c60e. Keep the Q12 input and weight, retain the Q12 output path, and add a generic natural-precision Linear output. Prepare the bias by exact integer scaling before commitment. Freeze the selected output precision, ranges, relation version and layout in the graph identity.

Compare both modes using the same 64-token input, static GPT-2 weights, Q12 LayerNorm, research security parameters and Release environment. Run Model Commit, Inference, Prove and Verify, independent saved-proof verification, integer-reference comparisons, negative tests and affected workspace checks. Record protocol counts, timing, proof bytes, memory, FP32 error and limits. Stop at QKV.

## Completed acceptance

The [results and evidence](../../research/step4221-q24/RESULTS.md) record both real 64-token Model runs, independent proof verification, the retained Q12 compatibility check, the independent numerical reference, negative cases, and the affected workspace tests. Work stops at QKV; no following operator is included.
