#!/usr/bin/env bash
# Existing fixture environment and manager lease are prerequisites.
set -euo pipefail
case "${1:-}" in
  model) test_name=full_block::lifecycle::real_independent_bucket_model ;;
  replay) test_name=full_block::replay::independent_bucket_saved_proof_verifier ;;
  *) echo 'usage: run_block.sh model|replay [additional cargo test arguments]' >&2; exit 2 ;;
esac
shift
cargo test --release --locked --offline -p zkie-gpt2-124m-block --all-features \
  --test full_block_model "$test_name" "$@" -- --exact --ignored --nocapture
