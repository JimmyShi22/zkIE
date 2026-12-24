#!/usr/bin/env bash
# Provision the machine and Cargo cache before running. No downloads are needed.
set -euo pipefail
out=${1:?usage: reproduce-64.sh OUTPUT_DIRECTORY}
mkdir -p "$out"
out=$(cd "$out" && pwd)
cd "$(git rev-parse --show-toplevel)"
export RUST_TEST_THREADS=1 ZKIE_BATCH_TOKENS=64
export ZKIE_BATCH_PROOF="$out/proof-64.bin"
export ZKIE_PROTOCOL_METRICS="$out/protocol.csv"
export ZKIE_BATCH_LAYOUT="$out/layout.csv"
export ZKIE_BATCH_TIMINGS="$out/nodes.csv"
export ZKIE_RESULT_DIR="$out"
python3 - <<'PYRUN'
import os,resource,subprocess,sys,time
out=os.environ["ZKIE_RESULT_DIR"]
cmd=["cargo","test","--release","--offline","--locked","-p","zkie-gpt2-124m-block","--features","research-test-hooks","--test","batch","batch_native_model","--","--exact","--nocapture"]
if os.environ.get("ZKIE_CPUSET"): cmd=["taskset","-c",os.environ["ZKIE_CPUSET"]]+cmd
with open(out+"/model64.log","w") as f:
    t=time.monotonic()
    p=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
    f.write("\nprocess_elapsed_seconds=%.6f\nprocess_peak_rss_kib=%d\nexit=%d\n"%(time.monotonic()-t,resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,p.returncode))
sys.exit(p.returncode)
PYRUN
runner=()
if [[ -n "${ZKIE_CPUSET:-}" ]]; then runner=(taskset -c "$ZKIE_CPUSET"); fi
"${runner[@]}" cargo test --release --offline --locked -p zkie-gpt2-124m-block --features research-test-hooks --test batch batch_saved_proof -- --ignored --exact --nocapture > "$out/independent.log" 2>&1
sha256sum "$out/model64.log" "$out/independent.log" "$out/proof-64.bin" "$out/layout.csv" "$out/nodes.csv" "$out/protocol.csv" > "$out/SHA256SUMS"
