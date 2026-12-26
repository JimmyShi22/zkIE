#!/usr/bin/env bash
# Run on the granted host with the variables documented in README.md.
set -euo pipefail
: "${ZKIE_EVIDENCE:?Set evidence destination}"
: "${ZKIE_TABLES:?Set certified table directory}"
mkdir -p "$ZKIE_EVIDENCE"
test -z "$(git status --porcelain)"
{
 git rev-parse HEAD
 git rev-parse HEAD^{tree}
 git ls-tree -r HEAD -- Cargo.toml Cargo.lock crates models | sha256sum
 git log -1 --format='%an <%ae> | %cn <%ce>'
 date -Is
} > "$ZKIE_EVIDENCE/source.txt"
export RUST_TEST_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cargo fmt --check > "$ZKIE_EVIDENCE/fmt.log" 2>&1
taskset -c 0-15 cargo test --locked --offline --workspace > "$ZKIE_EVIDENCE/workspace.log" 2>&1
taskset -c 0-15 cargo test --release --locked --offline --workspace --no-run > "$ZKIE_EVIDENCE/release-build.log" 2>&1
taskset -c 0-15 research/step4262-softmax-precision/run_targeted.sh > "$ZKIE_EVIDENCE/targeted.log" 2>&1
ZKIE_EVIDENCE="$ZKIE_EVIDENCE/models" research/step4262-softmax-precision/run_models.sh > "$ZKIE_EVIDENCE/model-driver.log" 2>&1
(
 cd "$ZKIE_EVIDENCE"
 find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
)
printf 'final_validation=passed\n' | tee "$ZKIE_EVIDENCE/COMPLETE"
