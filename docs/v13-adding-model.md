# Adding a deterministic Model to V2

1. Add an independent crate under `models/` and implement
   `zkie_engine::Model`. The verifier owns the expected public statement,
   approved ProofDAGId and static commitments.
2. Supply complete typed numeric settings for each node instance. Validate
   shape, scale, bounds and supported conversions before constructing the
   graph; compile canonical frozen node and port contracts into its identity.
   A new numerical setting is supported only when Compute, Prove and Verify
   implement the same relation.
3. Compose reviewed Graph relations, Claim/Transcript wiring and static and
   dynamic DataNodes. An operator's claims must be routed, reduced or
   authenticated, including shared and virtual data.
4. Implement deterministic Compute and the complete request key. Inference
   returns a request-bound context; Prove may reuse only a matching context.
   Use the Engine Scheduler abstraction for ordinary and observed execution.
5. Exercise Commit, Inference, Prove and Verify via the unified Model. Compare
   an independent integer reference, verify the saved proof in a separate
   process and retain negative, numeric and graph tests. Measure the same
   four stages independently, with explicit experimental parameters.

Current packed builders and nonlinear relations cover limited fixed
configurations. Current Core APIs use concrete WHIR/Goldilocks types, and the
graph's `Rc` relation storage is not yet parallel-ready. A new relation may
still require serialization or builder registration. Do not add model-name
branches to Engine.
