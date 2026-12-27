# Reproduction and retained replay

Build/test only on the authorized test host. Restore the pinned source and authenticated real fixtures listed in the internal replay manifest. No credentials or private machine locations are required in the repository.

## Ordinary regression
    cargo test --workspace --all-features --release --locked --offline --no-fail-fast -- --test-threads=1
    cargo test --workspace --all-features --locked --offline --no-run
    cargo test --workspace --release --locked --offline --no-run
    cargo fmt --all -- --check

Observed: 318 passed / 0 failed / 51 explicit ignores, including external-artifact and historical long-test entries. Selected actual-model ignored tests below were separately executed. No default ignored test was converted from an ordinary test to bypass acceptance.

## Actual model
Compile the gpt2-124m-block causal_softmax_model integration-test binary with research-test-hooks (the final measurement used Workspace all-features). The historical test filename still exercises the unique full Gpt2Block, not just Softmax.

Set authenticated fixtures through ZKIE_QKV_DIR, ZKIE_SOFTMAX_NUMERIC, ZKIE_SOFTMAX_TABLE, ZKIE_PROJECTION_NUMERIC, ZKIE_LN2_NUMERIC, ZKIE_MLP_NUMERIC, ZKIE_GELU_TABLE and ZKIE_MLP_OUTPUT_NUMERIC. ZKIE_PROBABILITY_BITS=15, no ZKIE_PROJECTION_Q7. Set ZKIE_REFERENCE60, ZKIE_GELU_REFERENCE and ZKIE_STAGE_REFERENCE to the frozen nearest_up integer oracle. Set ZKIE_PUBLISHED_COMMITMENT/ID/PROOF to new output files, never archived baseline files. Use RUST_TEST_THREADS=1, OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, MKL_NUM_THREADS=1.

    taskset -c 0-15 "$MEASURED_MODEL_TEST" real_60_independent_bucket_model --ignored --exact --nocapture --test-threads=1
    taskset -c 0-15 "$MEASURED_MODEL_TEST" independent_bucket_saved_proof_verifier --ignored --exact --nocapture --test-threads=1
    taskset -c 0-15 "$MEASURED_MODEL_TEST" independent_bucket_basic_16_and_512 --ignored --exact --nocapture --test-threads=1

The saved-proof verifier is a separate process. Internal replay/verify-existing.sh contains the resolved environment and uses the retained measured binary; it does not generate another proof. Public input is L60 Q12, output T64 Q12 with padding zero. New-format rejection of the archived RNE proof additionally uses ZKIE_OLD_RNE_BLOCK_PROOF and archived_rne_block_proof_is_rejected.

## Offline comparisons
reference.py accepts --fixtures, --capture, --gelu-table, --fc, --projection, --baseline and --out. The --baseline directory is the archived 4.2.12 RNE reference, whose LN internal conversions are Floor. It writes separate baseline_rne, floor and nearest_up tensors. No proof library is imported.

attribution.py consumes only the already frozen baseline_rne tensors and fixtures. See ATTRIBUTION.md for its exact scope. Uniform Floor is not the older archived Floor splice.

## Evidence handling
The actual binary, successful proof bytes, publication/identity, public input/output, source/weights pins, frozen oracle tensors, logs and SHA256 manifest remain in authorized internal storage. EVIDENCE.md lists portable labels and hashes. Do not publish the data or add binary artifacts to Git. The final report commit changes only research/docs; measured production code and Rust tests match the recorded source/tree.

The Python timer records command/exit/wall/CPU. RSS for the normal model comes from its /proc VmHWM before controls. Whole-model negative-test peak is reported separately. Do not interpret compiler-wrapper or subsequent shell-inherited maximum-RSS fields as per-operator memory.
