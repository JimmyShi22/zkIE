"""Compare existing frozen outputs only; never runs inference or proving."""
import argparse, csv, json, hashlib
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
p.add_argument("--old",type=Path,required=True)
p.add_argument("--mixed",type=Path,required=True)
p.add_argument("--capture",type=Path,required=True)
p.add_argument("--out",type=Path,required=True)
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
fp=np.load(a.capture)["layer0.block.output"].reshape(-1,768)[:60].astype(float)
paths={k:a.old/k for k in ["baseline_rne","floor","nearest_up"]}
paths["mixed"]=a.mixed
arrays={k:np.fromfile(v/"output.i64le",dtype="<i8").reshape(64,768)[:60] for k,v in paths.items()}
errors={k:v/4096-fp for k,v in arrays.items()}
positions={k:tuple(map(int,np.unravel_index(np.abs(e).argmax(),e.shape))) for k,e in errors.items()}
rows=[]
for t,c in sorted(set(positions.values())):
 for k in paths:
  row=dict(token=t,channel=c,strategy=k,is_strategy_max=positions[k]==(t,c),fp32=float(fp[t,c]),output_integer=int(arrays[k][t,c]),output=float(arrays[k][t,c])/4096,signed_error=float(errors[k][t,c]),absolute_error=float(abs(errors[k][t,c])))
  # Same coordinate, frozen branches. These are observations, not independent
  # additive causal estimates of all preceding nonlinear stages.
  for name in ["shared","ln2","mlp","projection"]:
   v=np.fromfile(paths[k]/(name+".i64le"),dtype="<i8").reshape(64,768)
   row[name+"_integer"]=int(v[t,c])
  rows.append(row)
with (a.out/"max-coordinate-union.csv").open("w") as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
summary={}
for k,e in errors.items():
 v=np.abs(e).ravel()
 summary[k]=dict(max_coordinate=positions[k],signed_mean=float(e.mean()),mae=float(v.mean()),max=float(v.max()),p99=float(np.quantile(v,.99)),p999=float(np.quantile(v,.999)),rmse=float(np.sqrt(np.mean(e*e))),sample_min=int(arrays[k].min()),sample_max=int(arrays[k].max()),sample_fits_signed16=bool(np.all((arrays[k]>=-32768)&(arrays[k]<=32767))),output_sha256=hashlib.sha256((paths[k]/"output.i64le").read_bytes()).hexdigest())
(a.out/"frozen-comparison.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))
