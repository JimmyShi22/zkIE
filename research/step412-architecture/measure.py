#!/usr/bin/env python3
"""Time a single Linux child process and report whole-process peak RSS."""
import resource
import subprocess
import sys
import time

if len(sys.argv) < 2:
    raise SystemExit("usage: measure.py COMMAND [ARG ...]")
start = time.perf_counter()
result = subprocess.run(sys.argv[1:], check=False)
elapsed = time.perf_counter() - start
peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
print(f"whole_test_wall_seconds={elapsed:.6f}", flush=True)
print(f"peak_rss_kib={peak}", flush=True)
print(f"test_exit={result.returncode}", flush=True)
raise SystemExit(result.returncode)
