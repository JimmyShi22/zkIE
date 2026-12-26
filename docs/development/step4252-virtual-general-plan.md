# Step 4.2.5.2: virtual claim generalization

Baseline: dc4286919156d5c9a9941895f9e0d263425b5ce2. Status: implementation and final-source validation complete; awaiting review. See the Step 4.2.5.2 report for measured boundaries and remaining commitments.

- Inventory actual commitments and openings by owner, separating static data, public deterministic tensors, auxiliary witness, produced intermediates, and protocol-internal witness.
- Generalize producer-side virtual reductions and public tensor evaluation for Score, Softmax and range inputs without changing numeric relations or bypassing request/transcript/claim binding.
- Reuse authenticated static commitments; preserve required auxiliary and protocol witness commitments and document their reasons.
- After targeted checks, test the actual Block entry point, independent verifier and integer reference with 60 real tokens, and run ordinary workspace tests. Record concrete scoped counts, timing overlaps and limitations.
- Freeze and bind all configuration, update architecture documentation, and release the granted resources after completion or blockage.
