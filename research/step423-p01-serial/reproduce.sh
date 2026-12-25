#!/usr/bin/env bash
set -euo pipefail
: "${ZKIE_QKV_DIR:?set to the authorized real input and weight directory}"
: "${ZKIE_SCORE_REFERENCE:?set to the independent integer reference}"
: "${ZKIE_SCORE_PROOF:?set to a writable proof path}"
export RUST_TEST_THREADS=1 RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ZKIE_RANGE_TRACE=1
cargo fmt --all -- --check
cargo test --locked -p zkie-core --lib --test serial_sumcheck --test range_dimensions
cargo test --locked --workspace --no-run
cargo test --release --locked --workspace --no-run
cargo test --release --locked -p zkie-gpt2-124m-block --features research-test-hooks --test attention_score_model --no-run
taskset -c 0 cargo test --release --locked -p zkie-gpt2-124m-block --features research-test-hooks --test attention_score_model real_64_score_model -- --ignored --exact --nocapture
taskset -c 0 cargo test --release --locked -p zkie-gpt2-124m-block --features research-test-hooks --test attention_score_model verify_saved_score_proof -- --ignored --exact --nocapture
# To verify the previous proof, set ZKIE_SCORE_PROOF to its saved path and run
# the verify command separately in a fresh process.
