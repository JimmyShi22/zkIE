#!/usr/bin/env python3
"""Measure capture coverage of the restricted Model static score/V ranges."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument("--capture",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
args=p.parse_args()
def sha(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for part in iter(lambda:f.read(1048576),b""):h.update(part)
 return h.hexdigest()
manifest_path=args.capture/"manifest.json";manifest=json.loads(manifest_path.read_text());results=[]
for name in ["random_0_512","random_0_1024"]:
 case=next(c for c in manifest["cases"] if c["name"]==name and c["split"]=="validation")
 path=args.capture/case["path"]
 if sha(path)!=case["sha256"]:raise ValueError("capture hash")
 n=case["length"];valid=np.tril(np.ones((n,n),dtype=bool))
 out=dict(case=name,capture_sha256=case["sha256"],manifest_sha256=sha(manifest_path),
  valid_scores=0,scores_outside_model_range=0,max_abs_score_integer=0,
  value_entries=0,values_outside_model_range=0,max_abs_value_integer=0)
 with np.load(path) as data:
  for layer in range(2):
   x=data[f"layer{layer}.softmax.input"][0]
   v=data[f"layer{layer}.attn.c_attn.v"]
   if not np.isfinite(v).all():raise ValueError("nonfinite V")
   scaled_v=np.rint(np.ldexp(v.astype(np.float64),12))
   if np.max(np.abs(scaled_v))>=2**63:raise ValueError("V quantization overflow")
   vq=scaled_v.astype(np.int64)
   out["value_entries"]+=vq.size
   out["values_outside_model_range"]+=int(np.count_nonzero(np.abs(vq)>=2**15))
   out["max_abs_value_integer"]=max(out["max_abs_value_integer"],int(np.abs(vq).max()))
   for head in range(12):
    values=x[head][valid].astype(np.float64)
    if not np.isfinite(values).all():raise ValueError("nonfinite score")
    scaled_x=np.rint(np.ldexp(values,27))
    if np.max(np.abs(scaled_x))>=2**63:raise ValueError("score quantization overflow")
    q=scaled_x.astype(np.int64)
    out["valid_scores"]+=q.size
    out["scores_outside_model_range"]+=int(np.count_nonzero(np.abs(q)>=2**35))
    out["max_abs_score_integer"]=max(out["max_abs_score_integer"],int(np.abs(q).max()))
 results.append(out)
args.output.write_text(json.dumps(results,indent=2)+"\n")
print(json.dumps(results,indent=2))
