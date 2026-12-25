#!/usr/bin/env bash
set -euo pipefail
: "${ZKIE_QKV_DIR:?}" "${ZKIE_SOFTMAX_NUMERIC:?}" "${ZKIE_SCORE_FILE:?}" "${ZKIE_EVIDENCE:?}"
mkdir -p "$ZKIE_EVIDENCE"
export RUST_TEST_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ZKIE_PUBLISHED_PROOF="$ZKIE_EVIDENCE/proof60.bin"
export ZKIE_PUBLISHED_COMMITMENT="$ZKIE_EVIDENCE/publication60.bin"
export ZKIE_PUBLISHED_ID="$ZKIE_EVIDENCE/publication-id.bin"
cores="${ZKIE_CPUSET:-0-15}"
git rev-parse HEAD > "$ZKIE_EVIDENCE/source-commit.txt"
git status --short > "$ZKIE_EVIDENCE/source-status.txt"
sha256sum "$ZKIE_QKV_DIR/validation-X.i64le" "$ZKIE_QKV_DIR/validation-W.i64le" \
  "$ZKIE_QKV_DIR/validation-B.i64le" "$ZKIE_SCORE_FILE" \
  "$ZKIE_SOFTMAX_NUMERIC/exp-q14-q20.i64le" > "$ZKIE_EVIDENCE/input-sha256.txt"
taskset -c "$cores" python3 research/step4243-v15/reference60.py \
  --qkv-dir "$ZKIE_QKV_DIR" --ln-fixture models/gpt2-124m-block/tests/fixtures/batch64-q12.json \
  --scores "$ZKIE_SCORE_FILE" --table "$ZKIE_SOFTMAX_NUMERIC/exp-q14-q20.i64le" \
  --out "$ZKIE_EVIDENCE/reference" > "$ZKIE_EVIDENCE/reference.log" 2>&1
export ZKIE_REFERENCE60="$ZKIE_EVIDENCE/reference/reference60-padded.i64le"
cargo fmt --all -- --check > "$ZKIE_EVIDENCE/fmt.log" 2>&1
taskset -c "$cores" cargo test --offline --workspace --no-run > "$ZKIE_EVIDENCE/debug-build.log" 2>&1
taskset -c "$cores" cargo test --offline --release --workspace --no-fail-fast -- --test-threads=1 > "$ZKIE_EVIDENCE/workspace.log" 2>&1
taskset -c "$cores" cargo test --offline --release -p zkie-gpt2-124m-block --features research-test-hooks --test causal_softmax_model --no-run > "$ZKIE_EVIDENCE/model-build.log" 2>&1
bin=$(sed -n 's/.*Executable tests\/causal_softmax_model.rs (\(.*\))/\1/p' "$ZKIE_EVIDENCE/model-build.log" | tail -1)
test -n "$bin"
taskset -c "$cores" python3 research/step424-causal-softmax/measure.py "$bin" real_60_independent_bucket_model --ignored --exact --nocapture > "$ZKIE_EVIDENCE/model60.log" 2>&1
taskset -c "$cores" "$bin" independent_bucket_saved_proof_verifier --ignored --exact --nocapture > "$ZKIE_EVIDENCE/independent60.log" 2>&1
taskset -c "$cores" "$bin" independent_bucket_basic_16_and_512 --ignored --exact --nocapture > "$ZKIE_EVIDENCE/buckets.log" 2>&1
taskset -c "$cores" cargo test --offline --release -p zkie-graph --test causal_softmax_lookup three_precision_real_tables_and_boundaries -- --ignored --exact --nocapture > "$ZKIE_EVIDENCE/lookup-tables.log" 2>&1
sha256sum "$ZKIE_PUBLISHED_PROOF" "$ZKIE_PUBLISHED_COMMITMENT" "$ZKIE_PUBLISHED_ID" "$ZKIE_REFERENCE60" "$ZKIE_EVIDENCE"/*.log > "$ZKIE_EVIDENCE/evidence-sha256.txt"
