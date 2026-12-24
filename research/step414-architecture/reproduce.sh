#!/usr/bin/env bash
# Run in the candidate workspace; set Cargo and CPU policy for your environment.
set -euo pipefail
cargo test --offline --locked --workspace -- --test-threads=1
cargo build --offline --locked -p zkie-gpt2-block --example gpt2_step41_full_graph_rows --example gpt2_step41_verify_saved --example step414_warm_inference
target_dir=${CARGO_TARGET_DIR:-target}
python3 research/step41-numeric/reference.py "$target_dir/debug/examples/gpt2_step41_full_graph_rows" --seeds 20
# Set a writable PROOF_PATH and use the printed graph identity for verification.
if [ -n "${PROOF_PATH:-}" ]; then
 ZKIE_RESEARCH_PROOF_PATH="$PROOF_PATH" cargo test --offline --locked -p zkie-gpt2-block --test v13_full_block_model full_model_four_phases_and_rejection -- --exact --nocapture --test-threads=1
 if [ -n "${DAG_ID:-}" ]; then "$target_dir/debug/examples/gpt2_step41_verify_saved" "$PROOF_PATH" 7 "$DAG_ID"; fi
fi
