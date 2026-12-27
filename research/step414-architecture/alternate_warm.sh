#!/usr/bin/env bash
# Compare the identical example built from the baseline and candidate worktrees.
set -euo pipefail
if [ "$#" -ne 2 ]; then echo "usage: $0 BASELINE_BINARY CANDIDATE_BINARY" >&2; exit 2; fi
base=$1; candidate=$2
run() { if [ -n "${CPUSET:-}" ]; then taskset -c "$CPUSET" "$1"; else "$1"; fi; }
for cycle in $(seq 1 20); do
 if (( cycle % 2 )); then order="base candidate"; else order="candidate base"; fi
 for which in $order; do
  echo "cycle=$cycle version=$which"
  if [ "$which" = base ]; then run "$base"; else run "$candidate"; fi
 done
done
