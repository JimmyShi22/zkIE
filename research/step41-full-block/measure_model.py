#!/usr/bin/env python3
"""Measure an already compiled Rust test binary; stdout is the complete log."""
import argparse
import resource
import subprocess
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("test_binary", help="compiled v13_full_block_model test executable")
args = parser.parse_args()
start = time.monotonic()
result = subprocess.run(
    [args.test_binary, "--exact", "full_model_four_phases_and_rejection", "--nocapture"],
    check=False,
)
print(f"whole_test_wall_seconds={time.monotonic() - start:.6f}", flush=True)
print(f"peak_rss_kib={resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss}", flush=True)
print(f"test_exit={result.returncode}", flush=True)
sys.exit(result.returncode)
