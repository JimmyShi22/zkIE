#!/usr/bin/env python3
"""Independent fixed-point projection and native FP32 comparison."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from safetensors import safe_open
p=argparse.ArgumentParser();p.add_argument("--weights",type=Path,required=True);p.add_argument("--capture",type=Path,required=True);p.add_argument("--context",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for x in iter(lambda:f.read(1<<20),b""): h.update(x)
 return h.hexdigest()
if sha(a.weights)!="248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707" or sha(a.capture)!="d92acb6c0d6a53db8f963ddc676ec33ff3c84354f1d78f1f4e1b1fe8c3cc9ec5": raise ValueError("fixture digest")
a.out.mkdir(parents=True,exist_ok=True)
with safe_open(a.weights,framework="np") as f:
 w=f.get_tensor("h.0.attn.c_proj.weight").astype(np.float64); bias=f.get_tensor("h.0.attn.c_proj.bias").astype(np.float64)
with np.load(a.capture) as d:
 native_y=d["layer0.attn.c_proj.output"][0,:60].astype(np.float64);native_x=d["layer0.attn.c_proj.input"][0,:60].astype(np.float64)
context=np.fromfile(a.context,dtype="<i8").reshape(12,64,64).transpose(1,0,2).reshape(64,768)
weight=np.rint(w*2**12).astype(np.int64);bq=np.rint(bias*2**51).astype(np.int64)
scaled=np.floor_divide(context,32); result=scaled@weight+bq
result[60:]=0
for name,x in [("weight-q12",weight),("bias-q51",bq),("output-q51",result)]: np.asarray(x,dtype="<i8").tofile(a.out/(name+".i64le"))
ref=context[:60].astype(np.float64)/2**44 @ w+bias
pred=result[:60].astype(np.float64)/2**51
def stats(x):
 x=np.abs(x).reshape(-1);return {"max":float(x.max()),"mean":float(x.mean()),"p99":float(np.quantile(x,.99)),"p999":float(np.quantile(x,.999))}
r={"weight_sha256":sha(a.weights),"capture_sha256":sha(a.capture),"context_sha256":sha(a.context),"upstream_vs_native_input":stats(context[:60].astype(np.float64)/2**44-native_x),"upstream_at_projection_vs_native_output":stats(ref-native_y),"projection_new_error":stats(pred-ref),"end_to_end_error":stats(pred-native_y),"valid_outputs":60*768,"note":"FP32 comparison uses native same-forward capture; high precision projection reference is an offline float64 calculation."}
for name in ["weight-q12","bias-q51","output-q51"]: r[name+"_sha256"]=sha(a.out/(name+".i64le"))
(a.out/"reference.json").write_text(json.dumps(r,indent=2)+"\n");print(json.dumps(r,indent=2))
