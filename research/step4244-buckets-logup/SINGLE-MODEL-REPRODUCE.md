# Single Block Model reproduction

Use the authorized input and reference fixtures and 16-PCS-thread 32/10
research settings described in REPRODUCE.md. Run reproduce.sh from a clean
committed source revision. It performs formatting, Debug workspace test-target
compilation, ordinary Release workspace regression, the actual 60-token
Gpt2Block entry point, fresh-process verification, integer-reference and
negative controls, T16/T512 basic checks and real lookup boundaries.

For the independent Block-specific T16 proof, run the causal_softmax_model
integration test block_16_component_pipeline_roundtrip with research-test-hooks,
--ignored --exact, and the same fixture environment. This is an additional
targeted test; it is not a substitute for the real 60-token proof.

For compatibility, invoke independent_bucket_saved_proof_verifier as a new
process against the previously saved baseline proof, publication and ID.
Keep baseline artifacts separate from newly generated files and compare hashes
before and after. Record the new and old proof, publication, DAG and measured
process scope. Standalone phase adapters live exclusively in tests/common;
their helper types are not public Model implementations.
