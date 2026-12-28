"""Collect the independently timed research probe; raw logs remain internal."""
import argparse,ast,csv,json,re
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument("--evidence",required=True)
p.add_argument("--output",required=True)
args=p.parse_args()
root=Path(args.evidence)
keys=("source_n","query_n","table_valid","table_domain","table_commit","query_commit",
      "lookup_prove","lookup_verify","bytes","partial_binding_prove",
      "partial_binding_verify","partial_binding_bytes","class_prove",
      "class_verify","class_bytes")
out=[]
for tokens in (64,512):
 for layout in ("13-12-12","16-16-5"):
  label=f"class-bind{tokens}-{layout}"
  s=(root/(label+".log")).read_text()
  row={"tokens":tokens,"layout":layout}
  for key in keys:
   m=re.search(r"(?<![A-Za-z_])"+key+r"=([^\s]+)",s)
   if not m:raise RuntimeError(f"missing {key} in {label}")
   row[key]=m.group(1)
  for key in ("metrics","binding_metrics","class_metrics"):
   m=re.search(r"(?<![A-Za-z_])"+key+r"=(\[.*?\])",s)
   if not m:raise RuntimeError(f"missing {key} in {label}")
   metrics={event:(count,ns) for event,count,ns in ast.literal_eval(m.group(1))}
   for event in ("pcs_commit","pcs_open","range_prove","merge_prove"):
    row[key+"_"+event+"_count"]=metrics[event][0]
    row[key+"_"+event+"_ns"]=metrics[event][1]
  usage=json.loads((root/(label+".json")).read_text())
  row["process_seconds"]=usage["elapsed_seconds"]
  row["process_peak_kib"]=usage["maxrss_kib"]
  row["exit"]=usage["exit"]
  out.append(row)
with open(args.output,"w",newline="") as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator="\n");w.writeheader();w.writerows(out)
print(f"rows={len(out)}")
