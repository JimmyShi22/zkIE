#!/usr/bin/env bash
set -euo pipefail
: "${GPT2_SNAPSHOT:?Set GPT2_SNAPSHOT to the identified weight snapshot}"
: "${GPT2_CAPTURE:?Set GPT2_CAPTURE to the native same-forward 64-token capture}"
: "${ZKIE_STUDY_DIR:?Set ZKIE_STUDY_DIR to a writable authorized artifact directory}"
mkdir -p "$ZKIE_STUDY_DIR"
python research/step421-batch/export_capture.py --capture "$GPT2_CAPTURE" --snapshot "$GPT2_SNAPSHOT" --fixture "$ZKIE_STUDY_DIR/fixture.json" --metrics "$ZKIE_STUDY_DIR/native-q12-metrics.json"
cmp "$ZKIE_STUDY_DIR/fixture.json" models/gpt2-124m-block/tests/fixtures/batch64-q12.json
cargo test --release --offline --locked -p zkie-core --test constant_floor --test range_dimensions
cargo test --release --offline --locked -p zkie-gpt2-124m-block --features research-test-hooks --test shape512
cargo test --release --offline --locked -p zkie-gpt2-124m-block --features research-test-hooks --test config_binding
for n in 2 16 32 64; do
 export ZKIE_BATCH_TOKENS="$n"
 export ZKIE_BATCH_PROOF="$ZKIE_STUDY_DIR/proof-$n.bin"
 export ZKIE_BATCH_TIMINGS="$ZKIE_STUDY_DIR/timings-$n.csv"
 export ZKIE_BATCH_LAYOUT="$ZKIE_STUDY_DIR/layout-$n.csv"
 cargo test --release --offline --locked -p zkie-gpt2-124m-block --features research-test-hooks --test batch batch_native_model -- --exact --nocapture --test-threads=1
 python research/step421-batch/summarize_nodes.py --timings "$ZKIE_BATCH_TIMINGS" --layout "$ZKIE_BATCH_LAYOUT" --output "$ZKIE_STUDY_DIR/node-summary-$n.json"
done
export ZKIE_BATCH_TOKENS=64 ZKIE_BATCH_PROOF="$ZKIE_STUDY_DIR/proof-64.bin"
cargo test --release --offline --locked -p zkie-gpt2-124m-block --features research-test-hooks --test batch batch_saved_proof -- --ignored --exact --nocapture --test-threads=1
