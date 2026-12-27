#!/usr/bin/env bash
set -euo pipefail
: "${ZKIE_TABLES:?Set certified table directory}"
export RUST_TEST_THREADS=1
cargo test --locked --offline -p zkie-graph output_precision_and_bucket_tolerance_are_checked
ZKIE_SOFTMAX_TABLE="$ZKIE_TABLES/exp-q14-q12.i64le" cargo test --release --locked --offline -p zkie-graph --test causal_softmax_tensor tensor_nonvirtual_q12_roundtrip -- --ignored --exact --nocapture
