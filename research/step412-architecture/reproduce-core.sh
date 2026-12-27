#!/usr/bin/env bash
set -euo pipefail
# Invoke from the workspace root on an authorized Linux host.
# CARGO_HOME and CARGO_TARGET_DIR may point to an isolated offline cache.
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp -R crates/zkie-core "$tmp/core"
cp "${ZKIE_CORE_LOCK:-research/step412-architecture/standalone-Cargo.lock}" "$tmp/core/Cargo.lock"
runner=()
if [[ -n ${CPUSET:-} ]]; then runner=(taskset -c "$CPUSET"); fi
"${runner[@]}" cargo run --locked --offline --manifest-path "$tmp/core/Cargo.toml" --example standalone_protocols
"${runner[@]}" cargo tree --locked --offline --manifest-path "$tmp/core/Cargo.toml" | tee "$tmp/tree"
if grep -Eq 'zkie-(graph|engine)|zkie-poc|zkie-gpt2' "$tmp/tree"; then exit 1; fi
