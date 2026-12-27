#!/usr/bin/env bash
set -euo pipefail
: "${ZKIE_QKV_DIR:?}" "${ZKIE_SOFTMAX_NUMERIC:?}" "${ZKIE_SCORE_FILE:?}" "${ZKIE_CHECKPOINT:?}" "${ZKIE_CAPTURE:?}" "${ZKIE_NUMERIC_PYTHON:?}" "${ZKIE_EVIDENCE:?}"
mkdir -p "$ZKIE_EVIDENCE"
export RUST_TEST_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ZKIE_PUBLISHED_PROOF="$ZKIE_EVIDENCE/proof60.bin" ZKIE_PUBLISHED_COMMITMENT="$ZKIE_EVIDENCE/publication60.bin" ZKIE_PUBLISHED_ID="$ZKIE_EVIDENCE/publication-id.bin"
cores="${ZKIE_CPUSET:-0-15}"
git rev-parse HEAD > "$ZKIE_EVIDENCE/source-commit.txt"
git rev-parse 'HEAD^{tree}' > "$ZKIE_EVIDENCE/source-tree.txt"
git status --short > "$ZKIE_EVIDENCE/source-status.txt"
test ! -s "$ZKIE_EVIDENCE/source-status.txt"
taskset -c "$cores" python3 research/step4243-v15/reference60.py --qkv-dir "$ZKIE_QKV_DIR" --ln-fixture models/gpt2-124m-block/tests/fixtures/batch64-q12.json --scores "$ZKIE_SCORE_FILE" --table "$ZKIE_SOFTMAX_NUMERIC/exp-q14-q20.i64le" --out "$ZKIE_EVIDENCE/reference" > "$ZKIE_EVIDENCE/reference.log" 2>&1
taskset -c "$cores" python3 research/step425-attention-value/reference.py --probabilities "$ZKIE_EVIDENCE/reference/reference60.i64le" --qkv "$ZKIE_EVIDENCE/reference/reference60-qkv.i64le" --capacity 64 --out "$ZKIE_EVIDENCE/context.i64le" > "$ZKIE_EVIDENCE/context-reference.log" 2>&1
taskset -c "$cores" "$ZKIE_NUMERIC_PYTHON" research/step426-projection/reference.py --weights "$ZKIE_CHECKPOINT" --capture "$ZKIE_CAPTURE" --context "$ZKIE_EVIDENCE/context.i64le" --out "$ZKIE_EVIDENCE/numeric" > "$ZKIE_EVIDENCE/projection-reference.log" 2>&1
taskset -c "$cores" python3 research/step426-projection/capacity.py "$ZKIE_CHECKPOINT" "$ZKIE_EVIDENCE/context.i64le" "$ZKIE_EVIDENCE/capacity.json" > "$ZKIE_EVIDENCE/capacity.log" 2>&1
export ZKIE_PROJECTION_NUMERIC="$ZKIE_EVIDENCE/numeric" ZKIE_REFERENCE60="$ZKIE_EVIDENCE/numeric/output-q51.i64le"
sha256sum "$ZKIE_QKV_DIR/validation-X.i64le" "$ZKIE_QKV_DIR/validation-W.i64le" "$ZKIE_QKV_DIR/validation-B.i64le" "$ZKIE_SCORE_FILE" "$ZKIE_SOFTMAX_NUMERIC/exp-q14-q20.i64le" "$ZKIE_CHECKPOINT" "$ZKIE_CAPTURE" > "$ZKIE_EVIDENCE/input-sha256.txt"
cargo fmt --all -- --check > "$ZKIE_EVIDENCE/fmt.log" 2>&1
taskset -c "$cores" cargo check --locked --offline -p zkie-gpt2-124m-block --lib --no-default-features > "$ZKIE_EVIDENCE/default-check.log" 2>&1
taskset -c "$cores" cargo test --locked --offline --workspace --no-run > "$ZKIE_EVIDENCE/debug-build.log" 2>&1
taskset -c "$cores" cargo test --locked --offline --release --workspace --no-fail-fast -- --test-threads=1 > "$ZKIE_EVIDENCE/workspace.log" 2>&1
taskset -c "$cores" cargo test --locked --offline --release -p zkie-gpt2-124m-block --features research-test-hooks --test causal_softmax_model --no-run > "$ZKIE_EVIDENCE/model-build.log" 2>&1
bin=$(sed -n 's/.*Executable tests\/causal_softmax_model.rs (\(.*\))/\1/p' "$ZKIE_EVIDENCE/model-build.log" | tail -1)
test -n "$bin"
taskset -c "$cores" python3 research/step424-causal-softmax/measure.py "$bin" real_60_independent_bucket_model --ignored --exact --nocapture > "$ZKIE_EVIDENCE/model60.log" 2>&1
taskset -c "$cores" "$bin" independent_bucket_saved_proof_verifier --ignored --exact --nocapture > "$ZKIE_EVIDENCE/independent60.log" 2>&1
taskset -c "$cores" "$bin" independent_bucket_basic_16_and_512 --ignored --exact --nocapture > "$ZKIE_EVIDENCE/buckets.log" 2>&1
taskset -c "$cores" "$bin" projection_precision_budget_changes_dag --ignored --exact --nocapture > "$ZKIE_EVIDENCE/precision-binding.log" 2>&1
python3 research/step4252-virtual-general/classify.py "$ZKIE_EVIDENCE/model60.log" "$ZKIE_EVIDENCE/pcs-classification.csv" > "$ZKIE_EVIDENCE/classification.log" 2>&1
sha256sum "$ZKIE_PUBLISHED_PROOF" "$ZKIE_PUBLISHED_COMMITMENT" "$ZKIE_PUBLISHED_ID" "$ZKIE_REFERENCE60" "$ZKIE_EVIDENCE"/*.log > "$ZKIE_EVIDENCE/evidence-sha256.txt"
