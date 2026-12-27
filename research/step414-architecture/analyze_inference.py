#!/usr/bin/env python3
"""Summarize the alternating, identical-entry-point warm-inference log."""
import re,statistics,sys
data={name:{key:[] for key in ("total","node","key","compute")} for name in ("base","candidate")}
cycle=version=None
seen=set()
for line in open(sys.argv[1],encoding="utf-8"):
 if m:=re.fullmatch(r"cycle=(\d+) version=(base|candidate)\n?",line):
  cycle=int(m[1]);version=m[2];seen.add((cycle,version));continue
 if m:=re.fullmatch(r"sample=(\d+) total_ns=(\d+) node_ns=(\d+) node_count=(\d+)\n?",line):
  if version is None or int(m[4])!=244:raise ValueError("node count or version")
  data[version]["total"].append(int(m[2])/1e6);data[version]["node"].append(int(m[3])/1e6);continue
 if m:=re.fullmatch(r"segments key_ns=(\d+) compute_ns=(\d+)\n?",line):
  data[version]["key"].append(int(m[1])/1e6);data[version]["compute"].append(int(m[2])/1e6);continue
 raise ValueError(line)
if seen!={(i,v) for i in range(1,21) for v in data}:raise ValueError("missing cycle")
for version in data:
 for metric,values in data[version].items():
  expected=60 if metric in ("total","node") else 20
  if len(values)!=expected:raise ValueError((version,metric,len(values)))
  ordered=sorted(values)
  print(f"{version} {metric} n={len(values)} min_ms={ordered[0]:.6f} median_ms={statistics.median(ordered):.6f} max_ms={ordered[-1]:.6f}")
