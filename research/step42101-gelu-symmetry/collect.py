#!/usr/bin/env python3
"""Extract recorded metrics; no proof generation."""
import argparse,ast,json,re,csv
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument("--evidence",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
s=(a.evidence/"final/model.log").read_text()
def line(tag):
 m=re.search("^"+re.escape(tag)+"=(.*)$",s,re.M)
 if not m:raise ValueError(tag)
 return m[1]
def duration(tag):
 z=line(tag).split()[0]
 for suffix,scale in (("ms",.001),("µs",.000001),("ns",1e-9),("s",1)):
  if z.endswith(suffix):return float(z[:-len(suffix)])*scale
def metrics(stage):
 return {name:dict(count=n,seconds=t/1e9) for name,n,t in ast.literal_eval(line("independent_bucket_"+stage).split("metrics=",1)[1])}
scopes={tag:ast.literal_eval(line(tag)) for tag in ("commit_scopes","prove_scopes","verify_scopes")}
node=ast.literal_eval(line("independent_node_timings").split(" dag=",1)[0]) if re.search("^independent_node_timings=",s,re.M) else None
if node is None:
 m=re.search(r"^([a-z_]*node_timings)=(.*) dag=",s,re.M);node=ast.literal_eval(m[2])
verifier=ast.literal_eval(line("verifier_node_timings"))
mem={}
for phase,v in re.findall(r"memory_stage=(\w+) (\[.*\])",s):
 mem[phase]={x.split(":")[0]:int(re.search(r"(\d+) kB",x)[1]) for x in ast.literal_eval(v)}
dag=bytes(ast.literal_eval(re.search(r"dag=ProofDagId\((\[.*?\])\)",s)[1])).hex()
obj=dict(stages={k:duration("independent_bucket_"+k) for k in ("commit","inference","prove","verify")},
 proof_bytes=int(re.search("proof_bytes=(\\d+)",s)[1]),dag=dag,
 metrics={k:metrics(k) for k in ("commit","prove","verify")},
 node_seconds={k:t/1e9 for k,t in node+verifier if not k.endswith("_count")},
 node_counts={k:t for k,t in node+verifier if k.endswith("_count")},memory_kib=mem,
 measure={k:float(v) for k,v in re.findall(r"measurement_(\w+)=(\d+(?:\.\d+)?)",s)},
 scopes={k:[dict(scope=n,event=e,count=c,seconds=t/1e9) for n,e,c,t in v] for k,v in scopes.items()})
a.out.mkdir(parents=True,exist_ok=True);(a.out/"results.json").write_text(json.dumps(obj,indent=2)+"\n")
with (a.out/"pcs-and-relation-scopes.csv").open("w") as f:
 w=csv.writer(f,lineterminator="\n");w.writerow(["phase","scope","event","count","seconds"])
 for phase,rows in scopes.items():
  w.writerows([phase,*row[:3],row[3]/1e9] for row in rows)
print(json.dumps({k:obj[k] for k in ("stages","proof_bytes","dag","memory_kib","measure")},indent=2))
print("GELU",{k:v for k,v in obj["node_seconds"].items() if "gelu" in k})
