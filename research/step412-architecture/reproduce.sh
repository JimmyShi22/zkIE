#!/usr/bin/env bash
set -euo pipefail
# Run on an authorized Linux host with Rust dependencies available offline.
# Set CARGO_HOME/CARGO_TARGET_DIR externally for the host's isolated cache.
# Set CPUSET externally if a specific CPU affinity is required.
# This runs both owning and historical compatibility test entry points.
runner=()
if [[ -n ${CPUSET:-} ]]; then runner=(taskset -c "$CPUSET"); fi
"${runner[@]}" cargo test --locked --offline --workspace -- --test-threads=1
# Isolate the full-Model test process from compilation for timing and RSS.
build_log=$(mktemp)
trap 'rm -f "$build_log"' EXIT
"${runner[@]}" cargo test --locked --offline -p zkie-gpt2-block --test v13_full_block_model --no-run 2>"$build_log"
cat "$build_log"
binary=$(sed -n 's/.*Executable tests\/v13_full_block_model.rs (\(.*\))/\1/p' "$build_log" | tail -1)
test -n "$binary" && test -x "$binary"
proof=${ZKIE_RESEARCH_PROOF_PATH:-/tmp/zkie-step412-proof.bin}
ZKIE_RESEARCH_PROOF_PATH="$proof" python3 research/step412-architecture/measure.py \
 "${runner[@]}" "$binary" full_model_four_phases_and_rejection --exact --nocapture --test-threads=1
"${runner[@]}" cargo run --locked --offline -p zkie-gpt2-block --example gpt2_step41_verify_saved -- \
 "$proof" 7 4f0a2113d4c86f6012f097a94b7ce1b6890afeab87ed63476688f1a31a82d2e1
sha256sum "$proof" "$proof.statement"
# Independent integer replay for generated and independent inputs.
"${runner[@]}" cargo build --locked --offline -p zkie-gpt2-block --example gpt2_step41_full_graph_rows
"${runner[@]}" python3 research/step41-numeric/reference.py \
 "${CARGO_TARGET_DIR:-target}/debug/examples/gpt2_step41_full_graph_rows" --seeds 20
