# Reproduce
Use authorized cached GPT-2 weights and the existing same-run random_64 capture.
The numerical script uses no Rust proving code:

    OPENBLAS_NUM_THREADS=1 python reference.py --weights "$GPT2_WEIGHTS" --gelu "$BASELINE_GELU_Q14" --capture "$NATIVE_CAPTURE" --out "$MLP_OUTPUT_NUMERIC"

Set the previous fixture variables from step42101-gelu-symmetry/REPRODUCE.md.
Additionally set ZKIE_MLP_OUTPUT_NUMERIC to the new numeric directory,
ZKIE_REFERENCE60 to output-q26.i64le, and ZKIE_GELU_REFERENCE to the preserved
baseline GELU output-q14.i64le. Keep Q15 probabilities, Q14 EXP, the same
symmetric GELU table, real weights, 16 PCS threads and research32/PoW10.

    ZKIE_EVIDENCE="$EVIDENCE/final" bash research/step4211-mlp-output/run.sh
    RUST_TEST_THREADS=1 taskset -c 0-15 cargo test --workspace --locked --offline
    taskset -c 0-15 cargo test --workspace --release --locked --offline --no-run
    cargo check -p zkie-gpt2-124m-block --lib --no-default-features --locked --offline
    cargo fmt --all -- --check

run.sh invokes the actual Gpt2Block C/I/P/V entry, then loads the saved
publication and proof in a separate verifier process. It also runs T16/T512
Commit/Inference and publication-budget binding checks. T512 uses 60 captured
tokens plus five valid zero input rows at L65, with remaining rows padded;
it is not a 512-real-token quality test or a complete 512 proof.

Targeted tests:
    cargo test -p zkie-graph --release --lib node::op_node::gelu::tensor::tests
    cargo test -p zkie-gpt2-124m-block --release --lib model::mlp::tests
    cargo test -p zkie-gpt2-124m-block --release --features research-test-hooks --test causal_softmax_model mlp_output_compute_reference -- --ignored --exact

Use the pinned tested source in VALIDATION.md. The ignored fixture tests are
explicitly run by run.sh; unrelated ignored historical long tests are not
silently counted as passing.
