#!/usr/bin/env bash
set -euo pipefail
# Run on an authorized Linux host; point Cargo to an isolated offline cache.
# The approved ID is the recorded identity for seed 7 and the fixed research backend.
dag=6580641499d1943cad8ccbdc487ccde05eab06baa88753d924094df61631b272
runner=()
if [[ -n ${CPUSET:-} ]]; then runner=(taskset -c "$CPUSET"); fi
"${runner[@]}" cargo test --locked --offline --workspace -- --test-threads=1
build_log=$(mktemp)
trap 'rm -f "$build_log"' EXIT
"${runner[@]}" cargo test --locked --offline -p zkie-gpt2-block --test v13_full_block_model --no-run 2>"$build_log"
binary=$(sed -n 's/.*Executable tests\/v13_full_block_model.rs (\(.*\))/\1/p' "$build_log" | tail -1)
test -n "$binary" && test -x "$binary"
proof=${ZKIE_RESEARCH_PROOF_PATH:-/tmp/zkie-step413-proof.bin}
ZKIE_RESEARCH_PROOF_PATH="$proof" python3 research/step412-architecture/measure.py \
 "${runner[@]}" "$binary" full_model_four_phases_and_rejection --exact --nocapture --test-threads=1
"${runner[@]}" cargo run --locked --offline -p zkie-gpt2-block --example gpt2_step41_verify_saved -- "$proof" 7 "$dag"
"${runner[@]}" cargo build --locked --offline -p zkie-gpt2-block --example gpt2_step41_full_graph_rows
"${runner[@]}" python3 research/step41-numeric/reference.py \
 "${CARGO_TARGET_DIR:-target}/debug/examples/gpt2_step41_full_graph_rows" --seeds 20
sha256sum "$proof" "$proof.statement"
