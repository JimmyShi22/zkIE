#!/usr/bin/env bash
set -euo pipefail
: "${ZKIE_QKV_DIR:?}" "${ZKIE_SOFTMAX_NUMERIC:?}" "${ZKIE_SCORE_FILE:?}" "${ZKIE_EVIDENCE:?}"
mkdir -p "$ZKIE_EVIDENCE"
export RUST_TEST_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ZKIE_PUBLISHED_PROOF="$ZKIE_EVIDENCE/proof60.bin"
export ZKIE_PUBLISHED_COMMITMENT="$ZKIE_EVIDENCE/publication.bin"
export ZKIE_PUBLISHED_ID="$ZKIE_EVIDENCE/publication-id.bin"
python3 research/step4243-v15/reference60.py --qkv-dir "$ZKIE_QKV_DIR" --ln-fixture models/gpt2-124m-block/tests/fixtures/batch64-q12.json --scores "$ZKIE_SCORE_FILE" --table "$ZKIE_SOFTMAX_NUMERIC/exp-q14-q20.i64le" --out "$ZKIE_EVIDENCE/reference"
export ZKIE_REFERENCE60="$ZKIE_EVIDENCE/reference/reference60-padded.i64le"
cores="${ZKIE_CPUSET:-0-15}"
taskset -c "$cores" cargo test --offline --release -p zkie-gpt2-124m-block --features research-test-hooks --test causal_softmax_model --no-run > "$ZKIE_EVIDENCE/build.log" 2>&1
bin=$(sed -n 's/.*Executable tests\/causal_softmax_model.rs (\(.*\))/\1/p' "$ZKIE_EVIDENCE/build.log" | tail -1)
test -n "$bin"
taskset -c "$cores" python3 research/step424-causal-softmax/measure.py "$bin" real_60_published_model --ignored --exact --nocapture > "$ZKIE_EVIDENCE/model60.log" 2>&1
taskset -c "$cores" "$bin" independent_published_60_verifier --ignored --exact --nocapture > "$ZKIE_EVIDENCE/independent60.log" 2>&1
taskset -c "$cores" python3 research/step424-causal-softmax/measure.py "$bin" real_64_published_comparison --ignored --exact --nocapture > "$ZKIE_EVIDENCE/model64.log" 2>&1
taskset -c "$cores" "$bin" real_16_bucket_rectangular_proof --ignored --exact --nocapture > "$ZKIE_EVIDENCE/model16.log" 2>&1
taskset -c "$cores" "$bin" real_512_bucket_construct --ignored --exact --nocapture > "$ZKIE_EVIDENCE/model512.log" 2>&1
