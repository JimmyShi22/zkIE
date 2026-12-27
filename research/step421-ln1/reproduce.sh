#!/usr/bin/env bash
set -euo pipefail
: "${GPT2_SNAPSHOT:?Set the verified GPT-2 snapshot directory}"
: "${GPT2_CAPTURE_ROOT:?Set the captured calibration/validation directory}"
: "${ZKIE_PROOF_PATH:?Set an authorized proof output path}"
export PYTHONDONTWRITEBYTECODE=1
python research/step421-ln1/numeric_reference.py --snapshot "$GPT2_SNAPSHOT" --capture "$GPT2_CAPTURE_ROOT/validation/random_0_2.npz" --output "${ZKIE_STUDY_DIR:?Set an authorized output directory}"
python research/step421-ln1/aggregate.py --snapshot "$GPT2_SNAPSHOT" --captures "$GPT2_CAPTURE_ROOT" --output "$ZKIE_STUDY_DIR/aggregate.json"
ZKIE_LN1_PROOF="$ZKIE_PROOF_PATH" cargo test --offline --locked -p zkie-gpt2-124m-block --test model native_input_model_commit_and_inference -- --exact --nocapture --test-threads=1
ZKIE_LN1_PROOF="$ZKIE_PROOF_PATH" cargo test --offline --locked -p zkie-gpt2-124m-block --test model verify_saved_in_fresh_process -- --ignored --exact --nocapture --test-threads=1
cargo test --offline --locked --workspace -- --test-threads=1
