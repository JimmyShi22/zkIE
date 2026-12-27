#!/usr/bin/env bash
set -euo pipefail
: "${ZKIE_EVIDENCE:?Set evidence output directory}"
: "${ZKIE_QKV_DIR:?Set QKV fixture directory}"
: "${ZKIE_SOFTMAX_NUMERIC:?Set existing softmax fixture directory}"
: "${ZKIE_SOFTMAX_TABLE:?Set certified Q15 EXP table path}"
: "${ZKIE_PROJECTION_NUMERIC:?Set Q15 projection fixture directory}"
: "${ZKIE_REFERENCE60:?Set independent complete Block Q12 output path}"
: "${ZKIE_LN2_NUMERIC:?Set LN2 weight and numeric fixture path}"
: "${ZKIE_MLP_NUMERIC:?Set c_fc Q12 weight and bias directory}"
: "${CARGO_TARGET_DIR:?Set Cargo target directory}"
export RUST_TEST_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export ZKIE_PROBABILITY_BITS=15
mkdir -p "$ZKIE_EVIDENCE"
export ZKIE_PUBLISHED_PROOF="$ZKIE_EVIDENCE/proof.bin"
export ZKIE_PUBLISHED_COMMITMENT="$ZKIE_EVIDENCE/commitment.bin"
export ZKIE_PUBLISHED_ID="$ZKIE_EVIDENCE/identity.bin"
taskset -c 0-15 cargo test --release --locked --offline -p zkie-gpt2-124m-block --features research-test-hooks --test causal_softmax_model --no-run > "$ZKIE_EVIDENCE/build.log" 2>&1
binary=$(sed -n 's/.*Executable tests\/causal_softmax_model.rs (\(.*\))/\1/p' "$ZKIE_EVIDENCE/build.log" | tail -1)
test -x "$binary"
sha256sum "$binary" > "$ZKIE_EVIDENCE/test-binary.sha256"
taskset -c 0-15 python3 research/step424-causal-softmax/measure.py "$binary" real_60_independent_bucket_model --ignored --exact --nocapture > "$ZKIE_EVIDENCE/model.log" 2>&1
taskset -c 0-15 "$binary" independent_bucket_saved_proof_verifier --ignored --exact --nocapture > "$ZKIE_EVIDENCE/independent.log" 2>&1
taskset -c 0-15 "$binary" independent_bucket_basic_16_and_512 --ignored --exact --nocapture > "$ZKIE_EVIDENCE/buckets.log" 2>&1
taskset -c 0-15 "$binary" projection_precision_budget_changes_dag --ignored --exact --nocapture > "$ZKIE_EVIDENCE/precision.log" 2>&1
sha256sum "$ZKIE_PUBLISHED_PROOF" "$ZKIE_PUBLISHED_COMMITMENT" "$ZKIE_PUBLISHED_ID" > "$ZKIE_EVIDENCE/artifacts.sha256"
