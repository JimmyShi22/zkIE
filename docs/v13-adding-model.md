# Adding a deterministic Model to V2

1. Create a crate under `models/` and implement `zkie_engine::Model` with
   verifier-owned statements and an explicit fixed numerical configuration.
2. Assemble a graph from `zkie_graph::builder` and existing relation nodes;
   define static and dynamic data, Claim and Transcript wiring, and the
   compiled numeric contract. Bind configuration, data commitments and the
   approved ProofDAGId through the existing interfaces.
3. Implement deterministic Compute and request-key encoding. Inference returns
   a request-bound context; Prove may reuse only a matching context. Verification
   uses public commitments and the caller's approved statement and graph identity.
4. Exercise Commit, Inference, Prove and Verify via the common Model interface.
   Compare with an independent integer reference, verify a saved proof in a new
   process, and run graph/claim and negative tests. Keep proof encoding versions
   explicit and report performance under fixed experimental parameters.
5. The Engine's `integer_benchmark::run` can measure a Model when its output
   implements `PartialEq`. The caller supplies the expected statement, approved
   verifier and public commitment projection. The measured Prove call receives a
   matching context but may include recomputation by a Model implementation.

The current packed builders and nonlinear relations cover limited fixed
configurations. A new relation may require Graph serialization and builder
registration; an unfamiliar protocol may require a Core implementation and a
Graph adapter. The current opening boundary uses WHIR/Goldilocks-specific types.
New models must not add model-name branches to Engine. Existing legacy
native/Hint experiments use `LegacyModel` and are not deterministic proof-mode
Models.
