#!/usr/bin/env bash
# Historical reproduction: run from commit 85ebde275684b11eadfbaab6e7b876d43031d18f.
set -euo pipefail
: "${ZKIE_QKV_DIR:?set to the authorized real-input and weight fixture directory}"
: "${ZKIE_SCORE_REFERENCE:?set to the independent integer reference}"
: "${ZKIE_SCORE_PROOF:?set to a writable path for the generated proof}"
export RAYON_NUM_THREADS=12 RUST_TEST_THREADS=1 ZKIE_RANGE_TRACE=1
cargo fmt --all -- --check
cargo test --locked -p zkie-core --lib --test parallel_sumcheck --test range_dimensions
cargo test --locked --workspace --no-run
cargo test --release --locked --workspace --no-run
cargo test --release --locked -p zkie-gpt2-124m-block --features research-test-hooks --test attention_score_model --no-run
taskset -c 0-15 cargo test --release --locked -p zkie-gpt2-124m-block --features research-test-hooks --test attention_score_model real_64_score_model -- --ignored --exact --nocapture
taskset -c 0-15 cargo test --release --locked -p zkie-gpt2-124m-block --features research-test-hooks --test attention_score_model verify_saved_score_proof -- --ignored --exact --nocapture
# To verify the earlier proof separately, set ZKIE_SCORE_PROOF to its saved path
# and run the last command in a fresh process.
