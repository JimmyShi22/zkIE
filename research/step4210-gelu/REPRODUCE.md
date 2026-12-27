# Reproduction

Use the recorded tested commit in VALIDATION.md and the existing authorized
real GPT-2 fixture archive. Heavy work runs only under an approved test-machine
lease. The original full-model entrypoint is retained.

Required archived inputs:

- GPT-2 snapshot 607a30d783dfa663caf39e06633721c8d4cfcd7e.
- Same-run random_64 native capture, SHA256 d92acb6c0d6a53db8f963ddc676ec33ff3c84354f1d78f1f4e1b1fe8c3cc9ec5.
- Step 4.2.9 c_fc Q24 output, SHA256 cd7ea5c8d5cdefb1391b707f75ac9eb8e207b6a97533c52f0f9cad6de3ffe804.
- Prior QKV, Q15 Softmax, projection and LN2 fixtures and c_fc Q12 weights/bias;
  their source and hashes remain in the previous stage manifest.

Set NATIVE_CAPTURE, MLP_Q24_INPUT and GELU_NUMERIC to these authorized paths.
The numerical scripts use NumPy; table generation uses mpmath 1.3.0.

    python research/step4210-gelu/calibrate.py --capture "$NATIVE_CAPTURE" --input "$MLP_Q24_INPUT" --out "$GELU_NUMERIC"
    python research/step4210-gelu/table.py --out "$GELU_NUMERIC"
    python research/step4210-gelu/reference.py --capture "$NATIVE_CAPTURE" --input "$MLP_Q24_INPUT" --table "$GELU_NUMERIC/gelu-new-q12-q14-c5.i64le" --out "$GELU_NUMERIC"

The selected certified table is also included in data/. The numerical
reference is independent Python-integer conversion/indexing followed by the
approved table, not a call into Rust Compute.

For the real-model runner, set:

- ZKIE_QKV_DIR, ZKIE_SOFTMAX_NUMERIC, ZKIE_SOFTMAX_TABLE.
- ZKIE_PROJECTION_NUMERIC, ZKIE_LN2_NUMERIC, ZKIE_MLP_NUMERIC.
- ZKIE_GELU_TABLE to the certified table above.
- ZKIE_REFERENCE60 to the independent output-q14.i64le.
- ZKIE_EVIDENCE and CARGO_TARGET_DIR to approved output directories.
- CARGO_HOME to the prepared dependency cache if using --offline.

    export RUST_TEST_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    bash research/step4210-gelu/run.sh

The runner compiles the Release model test entrypoint with research-test-hooks,
runs real_60_independent_bucket_model, then a separate
independent_bucket_saved_proof_verifier process on the same saved proof.
It also runs independent_bucket_basic_16_and_512 and
projection_precision_budget_changes_dag. It does not regenerate the proof
inside the independent verifier. PCS uses the existing explicit 16-thread
ExecutionResources; other arithmetic is serial.

    cargo test --workspace --locked --offline
    cargo test --workspace --release --locked --offline --no-run
    cargo fmt --all -- --check

Use the granted CPU affinity when running these commands. Default Workspace
execution excludes explicitly ignored historical/fixture long tests; those
are listed as ignored, not passed. The real-model ignored fixture test is
explicitly invoked by run.sh. The production build does not enable
research-test-hooks; no GELU mutation interface is exposed by default.

    python research/step4210-gelu/collect.py --evidence "$EVIDENCE_ROOT" --out research/step4210-gelu

Raw proof, publication, identity, output and logs are retained in the authorized
evidence archive; artifact-manifest.json provides relative names and hashes.
Sanitized test logs are included in evidence/. Reproduction must use the real
inputs and the approved static table; a mock or synthetic table is not a real
GPT-2 acceptance run.
