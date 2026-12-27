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
cand=json.loads((a.evidence/"numeric/candidates.json").read_text())
with (a.out/"candidate-grid.csv").open("w") as f:
 w=csv.writer(f,lineterminator="\n");w.writerow(["fin","fout","cutoff","signed_entries","signed_domain","positive_entries","positive_domain","tail_bound","tail_rounding_identical","end_to_end_mean","end_to_end_max","own_mean","own_max","negative_tail","positive_tail"])
 for c in cand["candidates"]:
  w.writerow([c["fin"],c["fout"],c["cutoff"],c["signed_entries"],c["signed_domain"],c["nonnegative_entries"],c["nonnegative_domain"],c["strict_tail_bound"],c["tail_rounding_identical_on_grid"],c["end_to_end_native"]["mean"],c["end_to_end_native"]["max"],c["gelu_total_same_integer_input"]["mean"],c["gelu_total_same_integer_input"]["max"],c["negative_tail"],c["positive_tail"]])
print(json.dumps({k:obj[k] for k in ("stages","proof_bytes","dag","memory_kib","measure")},indent=2))
print("GELU", {k:v for k,v in obj["node_seconds"].items() if "gelu" in k})
