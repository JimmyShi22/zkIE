# Step 4.2.1 Port and DataNode follow-up

Baseline: `76d8b77cf4b2a0dc3a741d8961da3c2d7135d5d5`. This work stays within the existing four-layer architecture and the LayerNorm model.

1. Require both proving and verification to finish the per-claim trace, with the existing shared-node, multiple-point, repeated-position, virtual and merge tests.
2. Use one frozen proof layout as the source of the proof program and the reversed compute wiring. Preserve numeric binding, ordering and transcript semantics.
3. Check each Rescale instance's frozen input/output precision and range at numeric-plan compilation, in addition to graph port and DataNode checks. Bind the existing relation configuration and numeric contracts into the DAG identity.
4. Issue the tensor Port coverage receipt only for completed internal computations or proofs, with the actual terminal slots and root present in the validated plans.
5. Compile Debug and Release workspace test targets, run focused framework and model tests, and run the real Q12 64-token model through Commit, Inference, Prove and Verify plus independent-process verification. Record the exact evidence and limitations in the research report.

The earlier numeric-port-coverage error occurred on an intermediate revision; its correction and the final source require separate test evidence. Historical model end-to-end runs are outside the daily regression policy.

Results, evidence, compatibility scope and remaining measurement limits are recorded in `research/step421-port-followup/RESULTS.md`.
