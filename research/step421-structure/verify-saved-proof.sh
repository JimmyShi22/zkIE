#!/usr/bin/env bash
# Verify the original 64-token Q12 proof; do not regenerate it.
set -euo pipefail
proof=${1:?usage: verify-saved-proof.sh PATH_TO_SAVED_PROOF}
expected=1a60506e2db95db9987aef1367157c1e6efc0545cd9165172e0e46567afeda25
actual=$(sha256sum "$proof" | cut -d " " -f 1)
test "$actual" = "$expected" || { echo "saved proof digest mismatch" >&2; exit 1; }
root=$(git rev-parse --show-toplevel)
cd "$root"
export ZKIE_BATCH_TOKENS=64 ZKIE_BATCH_PROOF="$proof" RUST_TEST_THREADS=1
runner=()
if [[ -n "${ZKIE_CPUSET:-}" ]]; then runner=(taskset -c "$ZKIE_CPUSET"); fi
"${runner[@]}" cargo test --release --offline --locked -p zkie-gpt2-124m-block --features research-test-hooks --test batch batch_saved_proof -- --ignored --exact --nocapture
