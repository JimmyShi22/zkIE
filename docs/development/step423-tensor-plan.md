# Step 4.2.3 — Tensor score and direct claims

Baseline: `d957312d20926868204bc0c71d2e203b1489222f`. This work retains the existing 64-token Q24/Q48/Q51 integer computation and signed 28-bit Q/K bounds. Mask, Softmax, EXP and value multiplication remain outside scope.

- Reduce the padded 12-head contraction with one Tensor sumcheck and two operand claims, and aggregate the Q and K range checks by tensor.
- Route the exact Q/K views to the fused projection, collect evaluations belonging to the same DataNode polynomial, reduce them to one claim per source chunk, and continue through Linear to LayerNorm. Each reduced claim remains an obligation until its producer proves it.
- Bind the layout, padding, range, protocol versions, model inputs and static data to the compiled model. Keep the original proof parameters and integer domain.
- Compile the workspace; run targeted Core, Graph, Engine and model tests; execute the real model and independent saved-proof verifier with negative controls. Compare Release metrics to the baseline using the same fixtures and research parameters.

See [the experiment](../../research/step423-tensor/README.md) for commands, data provenance and final evidence.

The range bit-tensor follow-up is tracked in [step423-p0-range-plan.md](step423-p0-range-plan.md); it remains Step 4.2.3.
