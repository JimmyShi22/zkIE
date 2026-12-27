# Step 4.2.6: concat and output projection

Baseline `fbaea0a406be61b500bbd3d014363253ecde440a`. Status: implementation and final-source validation complete; awaiting review. See the Step 4.2.6 report for measurements and limits.

1. Audit the existing tensor view, linear relation, numerical constraints, fixture provenance and static weight binding. Derive a conservative field-capacity bound from proven probability and value ranges and bound model weights; separate checked constraints from sample envelopes. Determine whether Q56 is supported before choosing a representation.
2. Implement the layout-only head concatenation and output projection through the existing Block entry point and reusable Graph/Core components. Bind precision, shape, weights, bias, padding and request context; preserve the upstream virtual claim chain.
3. Run targeted layout, shape, bounds, claim and negative tests. Complete one final real 60-token/T64 Model Commit, Inference, Prove and Verify, independent-process verification, independent integer reference and FP32 comparison. Check T16/T512 at the available level and run ordinary workspace tests.
4. Record measured node and full-model costs, PCS classification, numerical bounds, accuracy, source and evidence hashes. Update documentation and retain unresolved or unsupported conditions without treating them as proven. Release granted resources and fast-forward the review branch.
