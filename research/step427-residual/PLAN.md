# Step 4.2.7: Residual Add plan

Baseline: 0b03bcc6027e2f34a762b250c7f518a23ea4c5e0. Use the existing
Gpt2Block entry, Q15 Softmax output, Q39 Context and Q51 Projection.
Preserve other precision configurations and all existing constraints.

1. Audit the shared input's identity, its LN1 consumer and the existing
   virtual projection output; connect a tensor Add with exact configured
   Q12-to-Q51 alignment, preserving the input as the same DataNode.
2. Derive signed host and Goldilocks bounds for T16/T64/T512 from enforced
   input, normalized probability, V and committed projection-weight bounds.
   Reject unsupported configurations, never infer safety from observations.
3. Keep the projected output virtual, and route both residual branches
   through the existing shared-input terminal or claim merge. Evaluate
   public input directly where the existing architecture permits. Verify
   all required claims, request binding and output/padding semantics.
4. Compare an independent integer reference and original native FP32 on the
   same capture. Separate input quantization, upstream and residual error.
5. Run the actual Gpt2Block C/I/P/V, fresh-process verification and negative
   tests; T16/T512 basic checks, full workspace ordinary tests, Debug/Release
   compilation, final-source evidence, and same-machine timing/PCS counts.
   Update the original architecture document and report, then fast-forward
   the existing PR and return the machine lease.
