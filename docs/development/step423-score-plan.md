# Step 4.2.3 — Scaled attention score

Baseline: `29892e7a383dbeb692daf6d48962d621b24c5358`. Extend the real 64-token LN + QKV model through the 12-head attention score only. Mask, Softmax, EXP and value multiplication are outside this step.

- Freeze a tensor MatMul configuration and prove both upstream operands; bind the head/slice layout, Q24 inputs, Q48 raw product and exact Q51 representation to the DAG.
- Authenticate integer operand bounds and every claim to the same fused QKV producer, continuing through Linear and LayerNorm. Range constraints are part of the proved domain, not observations.
- Compare all integer outputs with an independent integer reference and compare to the same-run native capture where its score is unmasked; distinguish offline reconstruction for the remaining entries.
- Run the real Model Commit, Inference, Prove, Verify, saved-proof independent verification, targeted negative tests and Debug/Release workspace test-target compilation. Record proof bytes, peak RSS, component timings and protocol counts against the existing Q24 baseline.

The current instance proves Q/K in the signed 28-bit integer interval `[-2^27, 2^27-1]` (real `[-8, 8)` at Q24). This is a configured legal domain, not a guarantee about arbitrary GPT-2 inputs. Inputs outside it are rejected; no precision is silently reduced.

The 64-token candidate and the tests described above are recorded in [the results](../../research/step423-attention-score/RESULTS.md); it is awaiting review. This does not start the next operator.

The follow-up Tensor contraction and direct Claim work is tracked separately in [step423-tensor-plan.md](step423-tensor-plan.md); this remains Step 4.2.3.
