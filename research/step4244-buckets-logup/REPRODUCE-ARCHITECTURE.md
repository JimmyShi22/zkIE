# Structure-only closeout reproduction

Use the same authorized fixtures, 16-thread PCS resources and research security
parameters as REPRODUCE.md. Run the existing reproduce.sh on a clean committed
source tree; it checks formatting, Debug test-target compilation, Release
ordinary Workspace tests, and the real T64 Model, separate-process verification,
and basic T16/T512 entry points. Save its logs and hashes.

Additionally compile the Release test target with research-test-hooks and invoke
the test named independent_bucket_saved_proof_verifier in a fresh process.
Set ZKIE_PUBLISHED_PROOF, ZKIE_PUBLISHED_COMMITMENT, ZKIE_PUBLISHED_ID and
ZKIE_REFERENCE60 to the *previously saved* d987565 artifacts, not regenerated
ones; set ZKIE_QKV_DIR and ZKIE_SOFTMAX_NUMERIC to the same captured inputs.
The test uses model::block::Gpt2Block to load the trusted commitment and verify
the saved proof. Check artifact hashes before and after the test. Compare the
fresh proof, publication and DAG identity with the saved artifacts separately.

This study preserves source-level protocol names and serialized transcript and
proof bytes. The Rust public module paths have intentionally changed. The
recorded 32/10 security setting is for research only.
