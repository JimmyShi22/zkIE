#!/usr/bin/env bash
set -euo pipefail
: "${ZKIE_QKV_DIR:?}" "${ZKIE_SOFTMAX_NUMERIC:?}" "${ZKIE_SCORE_FILE:?}" "${ZKIE_CHECKPOINT:?}" "${ZKIE_CAPTURE:?}" "${ZKIE_NUMERIC_PYTHON:?}" "${ZKIE_EVIDENCE:?}"
cores="${ZKIE_CPUSET:-0-15}"
export RUST_TEST_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$ZKIE_EVIDENCE"
git rev-parse HEAD > "$ZKIE_EVIDENCE/source-commit.txt"
git rev-parse 'HEAD^{tree}' > "$ZKIE_EVIDENCE/source-tree.txt"
git status --short > "$ZKIE_EVIDENCE/source-status.txt"
test ! -s "$ZKIE_EVIDENCE/source-status.txt"
taskset -c "$cores" python3 research/step4243-v15/reference60.py --qkv-dir "$ZKIE_QKV_DIR" --ln-fixture models/gpt2-124m-block/tests/fixtures/batch64-q12.json --scores "$ZKIE_SCORE_FILE" --table "$ZKIE_SOFTMAX_NUMERIC/exp-q14-q20.i64le" --out "$ZKIE_EVIDENCE/reference" > "$ZKIE_EVIDENCE/reference.log" 2>&1
taskset -c "$cores" python3 research/step425-attention-value/reference.py --probabilities "$ZKIE_EVIDENCE/reference/reference60.i64le" --qkv "$ZKIE_EVIDENCE/reference/reference60-qkv.i64le" --capacity 64 --out "$ZKIE_EVIDENCE/context.i64le" > "$ZKIE_EVIDENCE/context-reference.log" 2>&1
taskset -c "$cores" "$ZKIE_NUMERIC_PYTHON" research/step4261-projection/reference.py --weights "$ZKIE_CHECKPOINT" --capture "$ZKIE_CAPTURE" --context "$ZKIE_EVIDENCE/context.i64le" --out "$ZKIE_EVIDENCE/numeric" > "$ZKIE_EVIDENCE/projection-reference.log" 2>&1
sha256sum "$ZKIE_QKV_DIR/validation-X.i64le" "$ZKIE_QKV_DIR/validation-W.i64le" "$ZKIE_QKV_DIR/validation-B.i64le" "$ZKIE_SCORE_FILE" "$ZKIE_SOFTMAX_NUMERIC/exp-q14-q20.i64le" "$ZKIE_CHECKPOINT" "$ZKIE_CAPTURE" > "$ZKIE_EVIDENCE/input-sha256.txt"
cargo fmt --all -- --check > "$ZKIE_EVIDENCE/fmt.log" 2>&1
taskset -c "$cores" cargo check --locked --offline -p zkie-gpt2-124m-block --lib --no-default-features > "$ZKIE_EVIDENCE/default-check.log" 2>&1
taskset -c "$cores" cargo test --locked --offline --workspace --no-run > "$ZKIE_EVIDENCE/debug-build.log" 2>&1
taskset -c "$cores" cargo test --locked --offline --release --workspace --no-fail-fast -- --test-threads=1 > "$ZKIE_EVIDENCE/workspace.log" 2>&1
taskset -c "$cores" cargo test --locked --offline --release -p zkie-gpt2-124m-block --features research-test-hooks --test causal_softmax_model --no-run > "$ZKIE_EVIDENCE/model-build.log" 2>&1
bin=$(sed -n 's/.*Executable tests\/causal_softmax_model.rs (\(.*\))/\1/p' "$ZKIE_EVIDENCE/model-build.log" | tail -1)
test -n "$bin"
for candidate in A B; do
  out="$ZKIE_EVIDENCE/$candidate"
  mkdir -p "$out"
  export ZKIE_PROJECTION_NUMERIC="$ZKIE_EVIDENCE/numeric/$candidate"
  export ZKIE_REFERENCE60="$ZKIE_PROJECTION_NUMERIC/output-q51.i64le"
  export ZKIE_PUBLISHED_PROOF="$out/proof60.bin" ZKIE_PUBLISHED_COMMITMENT="$out/publication60.bin" ZKIE_PUBLISHED_ID="$out/publication-id.bin"
  if [ "$candidate" = B ]; then export ZKIE_PROJECTION_Q7=1 ZKIE_PROJECTION_PEER="$ZKIE_EVIDENCE/numeric/A"; else unset ZKIE_PROJECTION_Q7; export ZKIE_PROJECTION_PEER="$ZKIE_EVIDENCE/numeric/B"; fi
  taskset -c "$cores" python3 research/step424-causal-softmax/measure.py "$bin" real_60_independent_bucket_model --ignored --exact --nocapture > "$out/model60.log" 2>&1
  taskset -c "$cores" "$bin" independent_bucket_saved_proof_verifier --ignored --exact --nocapture > "$out/independent60.log" 2>&1
  taskset -c "$cores" "$bin" independent_bucket_basic_16_and_512 --ignored --exact --nocapture > "$out/buckets.log" 2>&1
  taskset -c "$cores" "$bin" projection_precision_budget_changes_dag --ignored --exact --nocapture > "$out/precision-binding.log" 2>&1
  python3 research/step4252-virtual-general/classify.py "$out/model60.log" "$out/pcs-classification.csv" > "$out/classification.log" 2>&1
done
find "$ZKIE_EVIDENCE" -type f ! -name evidence-sha256.txt -print0 | sort -z | xargs -0 sha256sum > "$ZKIE_EVIDENCE/evidence-sha256.txt"
