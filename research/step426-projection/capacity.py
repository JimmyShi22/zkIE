#!/usr/bin/env python3
"""Offline field-capacity and integer rescaling comparison; not a proof."""
import argparse, hashlib, json, struct
from pathlib import Path

p=argparse.ArgumentParser(); p.add_argument("weights",type=Path);p.add_argument("context",type=Path);p.add_argument("output",type=Path);args=p.parse_args()
raw=args.weights.read_bytes();digest=hashlib.sha256(raw).hexdigest()
if digest != "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707": raise ValueError("unexpected pretrained checkpoint")
n=struct.unpack_from("<Q",raw)[0]; header=json.loads(raw[8:8+n]); off=8+n
def tensor(name,shape):
 d=header[name]
 if d["dtype"]!="F32" or d["shape"]!=shape: raise ValueError(name)
 a,b=d["data_offsets"];return [x[0] for x in struct.iter_unpack("<f",memoryview(raw)[off+a:off+b])]
w=tensor("h.0.attn.c_proj.weight",[768,768]);bias=tensor("h.0.attn.c_proj.bias",[768]);wq=[round(x*4096) for x in w]
col=[sum(abs(wq[i*768+k]) for i in range(768)) for k in range(768)]
P=(1<<64)-(1<<32)+1
C=list(struct.iter_unpack("<q",args.context.read_bytes())); C=[x[0] for x in C]
if len(C)!=12*64*64: raise ValueError("expected [12,64,64] context")
def rne(v,shift):
 q,r=divmod(v,1<<shift);half=1<<(shift-1);return q+int(r>half or (r==half and q%2!=0)) if shift else v
results={}
for t,tolerance in [(16,144),(64,192),(512,640)]:
 bound=((1<<20)+tolerance)*(1<<27)
 for shift in [0,4,5]:
  fmt=56-shift;cbound=(bound+(1<<shift)-1)//(1<<shift);bq=[round(x*2**fmt) for x in bias];out=max(cbound*col[k]+abs(bq[k]) for k in range(768));future=out+((1<<15)<<(fmt-12));
  results[f"T{t}_Q{fmt}"]={"context_original_abs":bound,"context_after_rescale_abs":cbound,"output_abs_bound":out,"residual_abs_bound_assuming_input_q12_signed16":future,"centered_field_limit":P//2,"output_fits":out<P//2,"residual_fits":future<P//2,"uniform_max_weight_linear_bound":cbound*max(map(abs,wq))*768+max(map(abs,bq))}
max_err=0.0;sum_err=0.0;max_floor=0.0;sum_floor=0.0;max_q56=0; count=0
for t in range(60):
 x=[C[(h*64+t)*64+d] for h in range(12) for d in range(64)];xq=[rne(v,5) for v in x];xf=[v//32 for v in x]
 for k in range(768):
  base=round(bias[k]*2**56);u=base+sum(x[j]*wq[j*768+k] for j in range(768));v=round(bias[k]*2**51)+sum(xq[j]*wq[j*768+k] for j in range(768));err=abs(u-32*v)/2**56;vf=round(bias[k]*2**51)+sum(xf[j]*wq[j*768+k] for j in range(768));ef=abs(u-32*vf)/2**56;max_floor=max(max_floor,ef);sum_floor+=ef;max_err=max(max_err,err);sum_err+=err;max_q56=max(max_q56,abs(u));count+=1
out={"checkpoint_sha256":digest,"context_sha256":hashlib.sha256(args.context.read_bytes()).hexdigest(),"maximum_abs_q12_weight":max(map(abs,wq)),"column_abs_sum_min":min(col),"column_abs_sum_max":max(col),"bounds":results,"observed_q56_abs_max":max_q56,"observed_q56_fits_centered_field":max_q56<P//2,"q51_vs_q56_output_max_abs":max_err,"q51_vs_q56_output_mean_abs":sum_err/count,"floor_q51_vs_q56_output_max_abs":max_floor,"floor_q51_vs_q56_output_mean_abs":sum_floor/count,"valid_outputs":count,"caveat":"Bounds conditional on actually enforcing probability row sum, nonnegative P, V signed-28, and exact authenticated weight/bias; this script neither binds weights nor proves these conditions. Sample error is not a proof bound."}
args.output.write_text(json.dumps(out,indent=2)+"\n");print(json.dumps(out,indent=2))
