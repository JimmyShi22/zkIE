#!/usr/bin/env python3
"""Current floor/sqrt/floor LN1 integer reference; no proof or verifier."""
import argparse,hashlib,json,math
from fractions import Fraction
from pathlib import Path
import numpy as np
from safetensors import safe_open
N=768
WEIGHT_SHA="248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
def digest(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for c in iter(lambda:f.read(1048576),b""):h.update(c)
 return h.hexdigest()
def round_even(n,d):
 q,r=divmod(n,d);return q+int(2*r>d or (2*r==d and q%2!=0))
def params(eps,fx,fb,lmin):
 e=round_even(N*eps.numerator*(1<<(2*fx)),eps.denominator)
 t=math.isqrt(N*(1<<(2*fx+2*fb)))
 if e<=0 or lmin<=0:raise ValueError("invalid static configuration")
 return e,t
def reference(x,g,b,eps,fx,fg,fb,fy,lmin=64):
 X=[int(np.rint(float(v)*(1<<fx))) for v in x]
 G=[int(np.rint(float(v)*(1<<fg))) for v in g]
 C=[int(np.rint(float(v)*(1<<fy))) for v in b]
 E,T=params(eps,fx,fb,lmin)
 total=sum(X);A,RA=divmod(total,N);V=[v-A for v in X];Q=sum(v*v for v in V)+E
 R=math.isqrt(Q);D=Q-R*R;L=max(R+1,lmin);B,U=divmod(T,L)
 if B<=0:raise ValueError("scale rounds to zero")
 Z=[v*B//(1<<fb) for v in V]
 shift=fg+fx-fy
 if shift<0:raise ValueError("unsupported affine scaling")
 Y=[(v*w//(1<<shift))+c for v,w,c in zip(Z,G,C)]
 return {"X":X,"G":G,"beta":C,"A":A,"RA":RA,"V":V,"Q":Q,"R":R,"D":D,"L":L,"B":B,"U":U,"T":T,"Z":Z,"Y":Y,"E":E,"max_abs_product":max(abs(v*B) for v in V)}
def main():
 p=argparse.ArgumentParser();p.add_argument("--snapshot",type=Path,required=True);p.add_argument("--capture",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
 weights=a.snapshot/"model.safetensors";config=a.snapshot/"config.json";assert digest(weights)==WEIGHT_SHA
 eps=Fraction(str(json.loads(config.read_text())["layer_norm_epsilon"]))
 with safe_open(weights,framework="np") as f:g=f.get_tensor("h.0.ln_1.weight");b=f.get_tensor("h.0.ln_1.bias")
 d=np.load(a.capture);x=d["layer0.ln1.input"][0];y=d["layer0.ln1.output"][0];assert x.shape==y.shape==(2,N)
 metrics=[]
 for bits in (8,10,12,14):
  rows=[reference(row,g,b,eps,bits,bits,bits,bits) for row in x]
  actual=np.array([r["Y"] for r in rows],dtype=np.float64)/(1<<bits);err=np.abs(actual-y)
  metrics.append({"fraction_bits":bits,"max_abs_error":float(err.max()),"mean_abs_error":float(err.mean()),"p99_abs_error":float(np.quantile(err,.99)),"E":rows[0]["E"],"T":rows[0]["T"],"A":[r["A"] for r in rows],"B":[r["B"] for r in rows],"Q":[r["Q"] for r in rows],"R":[r["R"] for r in rows]})
 a.output.mkdir(parents=True,exist_ok=True);np.savez(a.output/"native-ln1.npz",input=x,output=y,gamma=g,beta=b)
 result={"scheme":"floor-sqrt-floor","source":"openai-community/gpt2","revision":a.snapshot.name,"weights_sha256":digest(weights),"config_sha256":digest(config),"capture_sha256":digest(a.capture),"native_sha256":digest(a.output/"native-ln1.npz"),"shape":list(x.shape),"metrics":metrics,"status":"numeric reference only; proof incomplete"}
 (a.output/"numeric-results.json").write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2))
if __name__=="__main__":main()
