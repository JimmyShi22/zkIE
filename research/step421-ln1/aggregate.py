#!/usr/bin/env python3
"""Current integer scheme vs same-run native data, disjoint capture splits."""
import argparse,json,sys
from pathlib import Path
from fractions import Fraction
import numpy as np
from safetensors import safe_open
from numeric_reference import reference,digest,WEIGHT_SHA
def frac_bits(x):
 u=x.view(np.uint32);a=u & np.uint32(0x7fffffff);e=(a>>np.uint32(23)).astype(np.int32);m=a & np.uint32(0x7fffff)
 sig=np.where(e>0,m|np.uint32(0x800000),m).astype(np.uint32);tz=np.zeros(sig.shape,dtype=np.int32);t=sig.copy()
 for _ in range(23):
  even=(t!=0)&((t&1)==0);tz+=even;t=np.where(even,t>>1,t)
 return np.where(a==0,0,np.maximum(np.where(e>0,150-e-tz,149-tz),0))
def describe(x):
 z=np.asarray(x,dtype=np.float64);return {"count":int(z.size),"min":float(z.min()),"max":float(z.max()),"p50":float(np.quantile(z,.5)),"p90":float(np.quantile(z,.9)),"p99":float(np.quantile(z,.99)),"p999":float(np.quantile(z,.999))}

p=argparse.ArgumentParser();p.add_argument("--snapshot",type=Path,required=True);p.add_argument("--captures",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
manifest=json.loads((a.captures/"manifest.json").read_text());weights=a.snapshot/"model.safetensors";assert digest(weights)==WEIGHT_SHA==manifest["weights_sha256"]
with safe_open(weights,framework="np") as f:g=f.get_tensor("h.0.ln_1.weight");b=f.get_tensor("h.0.ln_1.bias")
result={"scheme":"floor-sqrt-floor","source":"same-run native FP32 eager captures","revision":a.snapshot.name,"weights_sha256":digest(weights),"manifest_sha256":digest(a.captures/"manifest.json"),"splits":{}}
for split in ("calibration","validation"):
 errors={x:[] for x in (8,10,12,14)};rows={x:[] for x in errors};xs=[];input_f=[];output_f=[];files=[]
 for case in manifest["cases"]:
  if case["split"]!=split or case["length"]>32:continue
  path=a.captures/case["path"];assert digest(path)==case["sha256"]
  raw=np.load(path);inp=raw["layer0.ln1.input"][0];out=raw["layer0.ln1.output"][0]
  assert inp.shape==out.shape and inp.shape[1]==768
  input_f.extend(frac_bits(inp.astype(np.float32)).reshape(-1).tolist());output_f.extend(frac_bits(out.astype(np.float32)).reshape(-1).tolist())
  files.append({"name":case["name"],"sha256":case["sha256"],"tokens":case["tokens"]})
  for xr,yr in zip(inp,out):
   xs.extend(np.abs(xr).tolist())
   for bits in errors:
    r=reference(xr,g,b,Fraction(1,100000),bits,bits,bits,bits)
    errors[bits].extend(np.abs(np.array(r["Y"],dtype=np.float64)/(1<<bits)-yr).tolist())
    rows[bits].append({"q":r["Q"],"r":r["R"],"b":r["B"],"product":r["max_abs_product"],"clipped":r["L"]==64,"a":r["A"],"l":r["L"],"ra":r["RA"],"d":r["D"],"u":r["U"],"max_abs_v":max(map(abs,r["V"])),"max_abs_z":max(map(abs,r["Z"])),"max_abs_y":max(map(abs,r["Y"]))})
 def stats(z):
  z=np.asarray(z,dtype=np.float64);return {"count":int(z.size),"max":float(z.max()),"mean":float(z.mean()),"p99":float(np.quantile(z,.99)),"p999":float(np.quantile(z,.999))}
 result["splits"][split]={"files":files,"input_abs":stats(xs),"input_fraction_bits":describe(input_f),"output_fraction_bits":describe(output_f),"gamma_abs":describe(np.abs(g)),"beta_abs":describe(np.abs(b)),"gamma_fraction_bits":describe(frac_bits(g.astype(np.float32))),"beta_fraction_bits":describe(frac_bits(b.astype(np.float32))),"precisions":{str(bits):{"error":stats(errors[bits]),"A":describe([x["a"] for x in rows[bits]]),"B":describe([x["b"] for x in rows[bits]]),"L":describe([x["l"] for x in rows[bits]]),"RA":describe([x["ra"] for x in rows[bits]]),"D":describe([x["d"] for x in rows[bits]]),"U":describe([x["u"] for x in rows[bits]]),"max_abs_V":max(x["max_abs_v"] for x in rows[bits]),"max_abs_Z":max(x["max_abs_z"] for x in rows[bits]),"max_abs_Y":max(x["max_abs_y"] for x in rows[bits]),"max_Q":max(x["q"] for x in rows[bits]),"max_R":max(x["r"] for x in rows[bits]),"max_B":max(x["b"] for x in rows[bits]),"max_abs_product":max(x["product"] for x in rows[bits]),"lmin_rows":sum(x["clipped"] for x in rows[bits])} for bits in errors}}
 print(split,"files",len(files),"values",len(xs),file=sys.stderr,flush=True)
a.output.write_text(json.dumps(result,indent=2)+"\n")
