# Testing strategy

The primary development target is the real GPT-2 model and the reusable Core, Graph and Engine. For each operator iteration:

1. Run the new functionality and all directly affected shared Core, Graph and Engine protocol tests, including applicable security negative controls. Record the exact tests, inputs and outcomes.
2. Compile all workspace test targets. Historical reduced-Block end-to-end proofs, the full Graph runtime suite and old Softmax long tests are not routine requirements for every iteration.
3. Run the full historical regression at milestone acceptance or when a shared-protocol change warrants it. Retain already completed evidence, and report clearly which checks ran, which did not, and why. Stop a running redundant long test only at a safe boundary.

Historical models supervise generality and detect regressions. They do not justify model-specific framework logic or obstruct development of the real model. Once the real model provides sufficient coverage, evaluate retirement of redundant historical tests. This policy does not replace explicit acceptance criteria for an iteration.

For Step 4.2.1 specifically, the real 2x768 LN1 must pass complete Commit, Inference, Prove and Verify, independent saved-proof verification, integer-relation and Claim-closure checks, directly affected protocol tests, negative controls, and workspace compilation. The actual run and limitations are recorded in `../research/step421-ln1/RESULTS.md`; do not treat unexecuted tests or a compile-only check as runtime passes.

For organization-only verifier changes, also verify the same previously saved proof, record its digest and ProofDAGId, and compile all workspace test targets in both Debug and Release. This compatibility test is distinct from generating a new proof.

Step 4.2.6.2 compares directly generated Softmax tables at multiple frozen
output scales. Full-model checks use the approved instance and independent
integer reference; numerical simulation at another scale does not count as a
proof at that scale. Preserve unsupported configurations and their reason in
the report, and verify saved proofs in a separate process.
