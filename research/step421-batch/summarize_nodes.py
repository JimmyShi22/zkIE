#!/usr/bin/env python3
"""Aggregate successful prover node events, excluding compute and negative tests."""
import argparse, collections, csv, json
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("--timings",type=Path,required=True)
p.add_argument("--layout",type=Path,required=True)
p.add_argument("--output",type=Path,required=True)
a=p.parse_args()
with a.layout.open(newline="") as f:
 names={(r["graph"],r["node"]):r["relation"] for r in csv.DictReader(f)}
totals=collections.Counter()
with a.timings.open(newline="") as f:
 for r in csv.DictReader(f):
  if r["party"]=="prover" and r["phase"]=="prove":
   relation=names.get((r["graph"],r["node"]),r["graph"])
   totals[relation]+=int(r["nanos"])
total=sum(totals.values())
if total==0: raise ValueError("no prove events")
a.output.write_text(json.dumps({"node_prove_nanos":total,"relations":[{"name":k,"nanos":v,"share":v/total} for k,v in totals.most_common()]},indent=2)+"\n")
