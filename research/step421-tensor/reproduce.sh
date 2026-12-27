#!/usr/bin/env bash
# Run on a provisioned Linux test machine. The existing Q12 fixture is required.
set -euo pipefail
out=${1:?usage: reproduce.sh OUTPUT_DIRECTORY}
mkdir -p "$out"
out=$(cd "$out" && pwd)
cd "$(git rev-parse --show-toplevel)"
printf '%s\n' "$(git rev-parse HEAD)" > "$out/source-commit.txt"
export RUST_TEST_THREADS=1
runner=()
if [[ -n "${ZKIE_CPUSET:-}" ]]; then runner=(taskset -c "$ZKIE_CPUSET"); fi
run_check() { local name=$1; shift; "${runner[@]}" cargo test --release --offline --locked "$@" > "$out/$name.log" 2>&1; }
run_check workspace-targets --workspace --no-run
run_check core -p zkie-core --test constant_floor --test constant_divisor --test range_dimensions --test multipoint_dimensions
run_check graph -p zkie-graph --lib plan::runtime::tests
run_check builder -p zkie-graph --test builder_parameters --test protocol_versions
run_check engine -p zkie-engine --test broadcast_sum_graph --test tensor_dimension_graph
run_check model -p zkie-gpt2-124m-block --features research-test-hooks --test config_binding --test model
run_check batch-boundaries -p zkie-gpt2-124m-block --features research-test-hooks --test batch q12_
run_check layout -p zkie-gpt2-124m-block --test shape512
for n in 2 16 32 64; do
  python3 - "$n" "$out" <<'PY'
import os,resource,subprocess,sys,time
n=int(sys.argv[1]); out=sys.argv[2]; env=os.environ.copy()
env.update(ZKIE_BATCH_TOKENS=str(n),ZKIE_PROTOCOL_METRICS=f'{out}/protocol-{n}.csv',ZKIE_BATCH_LAYOUT=f'{out}/layout-{n}.csv',ZKIE_BATCH_TIMINGS=f'{out}/nodes-{n}.csv')
if n==64: env['ZKIE_BATCH_PROOF']=f'{out}/proof-64.bin'
cmd=['cargo','test','--release','--offline','--locked','-p','zkie-gpt2-124m-block','--features','research-test-hooks','--test','batch','batch_native_model','--','--exact','--nocapture']
if env.get('ZKIE_CPUSET'): cmd=['taskset','-c',env['ZKIE_CPUSET']]+cmd
with open(f'{out}/tokens-{n}.log','w') as f:
 t=time.monotonic(); result=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT); elapsed=time.monotonic()-t
 f.write(f'\nprocess_elapsed_seconds={elapsed:.6f}\nprocess_peak_rss_kib={resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss}\nexit={result.returncode}\n')
if result.returncode: raise SystemExit(result.returncode)
PY
done
ZKIE_BATCH_TOKENS=64 ZKIE_BATCH_PROOF="$out/proof-64.bin" "${runner[@]}" cargo test --release --offline --locked -p zkie-gpt2-124m-block --features research-test-hooks --test batch batch_saved_proof -- --ignored --exact --nocapture > "$out/independent.log" 2>&1
sha256sum "$out"/*.log "$out"/*.csv "$out"/proof-64.bin > "$out/SHA256SUMS"
