#!/usr/bin/env python3
"""Run one command and report wall, child CPU and peak RSS (Linux KiB)."""
import resource
import subprocess
import sys
import time

if len(sys.argv) < 2:
    raise SystemExit("usage: measure.py COMMAND [ARG ...]")
start = time.monotonic()
result = subprocess.run(sys.argv[1:], check=False)
elapsed = time.monotonic() - start
usage = resource.getrusage(resource.RUSAGE_CHILDREN)
cpu = usage.ru_utime + usage.ru_stime
print(f"measurement_wall_seconds={elapsed:.6f}", flush=True)
print(f"measurement_user_seconds={usage.ru_utime:.6f}", flush=True)
print(f"measurement_system_seconds={usage.ru_stime:.6f}", flush=True)
print(f"measurement_cpu_percent={100 * cpu / elapsed:.2f}", flush=True)
print(f"measurement_peak_rss_kib={usage.ru_maxrss}", flush=True)
print(f"measurement_exit_code={result.returncode}", flush=True)
raise SystemExit(result.returncode)
