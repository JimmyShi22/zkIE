#!/usr/bin/env bash
# Run on the authorized Linux host after generating and checking the fixtures.
set -euo pipefail
: "${ZKIE_EVIDENCE:?Set ZKIE_EVIDENCE to an output directory}"
: "${ZKIE_NUMERIC:?Set ZKIE_NUMERIC to the numeric output directory}"
: "${ZKIE_TABLES:?Set ZKIE_TABLES to the certified table directory}"
: "${ZKIE_QKV_DIR:?Set ZKIE_QKV_DIR to the captured QKV fixture directory}"
: "${ZKIE_SOFTMAX_NUMERIC:?Set ZKIE_SOFTMAX_NUMERIC to the legacy softmax fixture directory}"
: "${CARGO_TARGET_DIR:?Set CARGO_TARGET_DIR}"
export RUST_TEST_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$ZKIE_EVIDENCE"
cargo test --release --locked --offline -p zkie-gpt2-124m-block --features research-test-hooks --test causal_softmax_model --no-run > "$ZKIE_EVIDENCE/build.log" 2>&1
binary=$(sed -n 's/.*Executable tests\/causal_softmax_model.rs (\(.*\))/\1/p' "$ZKIE_EVIDENCE/build.log" | tail -1)
test -x "$binary"
sha256sum "$binary" > "$ZKIE_EVIDENCE/test-binary.sha256"
for bits in 10 11 12 13 14 15; do
  dir="$ZKIE_EVIDENCE/q$bits"; mkdir -p "$dir"
  export ZKIE_PROBABILITY_BITS="$bits" ZKIE_SOFTMAX_TABLE="$ZKIE_TABLES/exp-q14-q$bits.i64le" ZKIE_PROJECTION_NUMERIC="$ZKIE_NUMERIC/q$bits" ZKIE_REFERENCE60="$ZKIE_NUMERIC/q$bits/projection.i64le"
  export ZKIE_PUBLISHED_PROOF="$dir/proof.bin" ZKIE_PUBLISHED_COMMITMENT="$dir/commitment.bin" ZKIE_PUBLISHED_ID="$dir/identity.bin"
  peer=14; if [ "$bits" = 14 ]; then peer=15; fi
  export ZKIE_CROSS_BITS="$peer" ZKIE_CROSS_TABLE="$ZKIE_TABLES/exp-q14-q$peer.i64le" ZKIE_CROSS_NUMERIC="$ZKIE_NUMERIC/q$peer"
  taskset -c 0-15 python3 research/step424-causal-softmax/measure.py "$binary" real_60_independent_bucket_model --ignored --exact --nocapture > "$dir/model.log" 2>&1
  taskset -c 0-15 "$binary" independent_bucket_saved_proof_verifier --ignored --exact --nocapture > "$dir/independent.log" 2>&1
  taskset -c 0-15 "$binary" projection_precision_budget_changes_dag --ignored --exact --nocapture > "$dir/dag.log" 2>&1
  taskset -c 0-15 "$binary" independent_bucket_basic_16_and_512 --ignored --exact --nocapture > "$dir/buckets.log" 2>&1
  sha256sum "$dir/proof.bin" "$dir/commitment.bin" "$dir/identity.bin" > "$dir/artifacts.sha256"
  printf 'completed Q%s\n' "$bits"
done
ZKIE_PROBABILITY_BITS=16 ZKIE_SOFTMAX_TABLE="$ZKIE_TABLES/exp-q14-q16.i64le" ZKIE_PROJECTION_NUMERIC="$ZKIE_NUMERIC/q16" taskset -c 0-15 "$binary" unsafe_natural_precision_is_rejected --ignored --exact --nocapture > "$ZKIE_EVIDENCE/unsafe_natural_precision_is_rejected.log" 2>&1
ZKIE_PROBABILITY_BITS=10 ZKIE_SOFTMAX_TABLE="$ZKIE_TABLES/exp-q14-q10.i64le" ZKIE_PROJECTION_NUMERIC="$ZKIE_NUMERIC/q10" taskset -c 0-15 "$binary" q10_512_bucket_tolerance_is_rejected --ignored --exact --nocapture > "$ZKIE_EVIDENCE/q10_512_bucket_tolerance_is_rejected.log" 2>&1
