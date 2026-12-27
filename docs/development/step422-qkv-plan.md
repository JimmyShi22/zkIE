# Step 4.2.2: real GPT-2 LN + fused QKV

Baseline: `fe0d6a9d87ad84cbbdc8518d2ad9077213a86656`. Scope ends at Q, K and V.

1. Audit the reusable tensor/linear operators and shared DataNode/Claim interfaces, and retain the original 64-token LN fixture and baseline.
2. Obtain and authenticate the original GPT-2 weights and same-forward 64-token capture. Calibrate instance-level fixed-point ranges and choose explicit rounding and rescaling; distinguish observed ranges from enforced bounds.
3. Implement a reusable Tensor Linear operation and integrate the fused 768-to-2304 projection after LN using the existing architecture and the same authenticated intermediate value.
4. Compare all integer outputs to an independent reference, compare with the native FP32 capture, and run the single Model Commit, Inference, Prove and Verify flow, negative cases and independent verifier process.
5. Compile Debug/Release workspace test targets; run affected protocol and graph tests. Record source identity, evidence hashes, protocol/node counts, peak memory, stage timings and limitations. Preserve the original security parameters and historical results.

## Acceptance record

The frozen source and tests are recorded in the [QKV results](../../research/step422-qkv/RESULTS.md). The real 64-token Model run, independent saved-proof verification, numerical reference comparisons, targeted negative tests and Debug/Release workspace test-target compilation completed. Older long-running models were compiled under the current testing policy. Scope stops at Q, K and V; the next operator is not included.
