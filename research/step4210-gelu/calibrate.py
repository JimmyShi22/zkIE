#!/usr/bin/env python3
"""Offline same-run GELU calibration. Float64 values are measurements, not certified table rounding."""
import argparse,json,hashlib,math
from pathlib import Path
from fractions import Fraction
import numpy as np
p=argparse.ArgumentParser()
for k in ("capture","input","out"):p.add_argument("--"+k,type=Path,required=True)
a=p.parse_args()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(a.capture)=="d92acb6c0d6a53db8f963ddc676ec33ff3c84354f1d78f1f4e1b1fe8c3cc9ec5"
assert sha(a.input)=="cd7ea5c8d5cdefb1391b707f75ac9eb8e207b6a97533c52f0f9cad6de3ffe804"
def g(x):return .5*x*(1+np.tanh(math.sqrt(2/math.pi)*(x+.044715*x*x*x)))
def stats(v):
 v=np.abs(v).reshape(-1)
 return dict(max=float(v.max()),mean=float(v.mean()),p99=float(np.quantile(v,.99)),p999=float(np.quantile(v,.999)))
def tail(c):
 # a=sqrt(2/pi)>797/1000. exp(t)>=sum_{j=0}^{100}t^j/j!.
 t=2*Fraction(797,1000)*(c+Fraction(8943,200000)*c**3);s=Fraction(1);term=s
 for j in range(1,101):term=term*t/j;s+=term
 return Fraction(c)/s
xi=np.fromfile(a.input,dtype="<i8").reshape(64,3072)
x=xi[:60].astype(np.float64)/2**24
with np.load(a.capture) as z:
 nx=z["layer0.mlp.act.input"][0,:60].astype(np.float64)
 ny=z["layer0.mlp.act.output"][0,:60].astype(np.float64)
 assert np.array_equal(nx,z["layer0.mlp.c_fc.output"][0,:60])
candidates=[]
for fi in (10,12,14):
 shift=24-fi;s=1<<shift;q=xi[:60]//s;r=xi[:60]%s
 q=q+((r>s//2)|((r==s//2)&((q%2)!=0))).astype(np.int64)
 grid=q.astype(np.float64)/2**fi
 for fo in (12,14,16):
  for c in (4,5,6,8):
   # Model all configurations, including Fout<Fin: positive tail independently RNE.
   val=g(grid);val=np.where(grid < -c,0,np.where(grid>c,grid,val))
   yi=np.rint(val*2**fo).astype(np.int64);y=yi.astype(np.float64)/2**fo
   signed_entries=2*c*(1<<fi)+1;positive_entries=c*(1<<fi)+1
   exact_tail=tail(c)<Fraction(1,2**(fo+1)) and fo>=fi
   neg=grid < -c;pos=grid>c
   candidates.append(dict(fin=fi,fout=fo,cutoff=c,
    signed_entries=signed_entries,signed_domain=1<<(signed_entries-1).bit_length(),
    nonnegative_entries=positive_entries,nonnegative_domain=1<<(positive_entries-1).bit_length(),
    strict_tail_bound=float(tail(c)),tail_rounding_identical_on_grid=exact_tail,
    gelu_same_quantized_input=stats(y-g(grid)),gelu_total_same_integer_input=stats(y-g(x)),
    upstream_propagated=stats(g(x)-g(nx)),end_to_end_native=stats(y-ny),
    negative_tail=int(neg.sum()),positive_tail=int(pos.sum()),
    tail_absolute_error_sum=float(np.abs(y-g(grid))[neg|pos].sum()),
    zero_count=int((yi==0).sum())))
a.out.mkdir(parents=True,exist_ok=True)
result=dict(input_sha256=sha(a.input),capture_sha256=sha(a.capture),
 activation="gelu_new",valid_elements=x.size,padding_elements=4*3072,
 native_input=dict(min=float(nx.min()),max=float(nx.max()),abs_p99=float(np.quantile(np.abs(nx),.99)),abs_p999=float(np.quantile(np.abs(nx),.999)),abs_p9999=float(np.quantile(np.abs(nx),.9999))),
 native_kernel_vs_float64=stats(g(nx)-ny),candidates=candidates,
 scope="offline numerical measurements only; no GELU Model proof yet")
(a.out/"candidates.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps({k:v for k,v in result.items() if k!="candidates"},indent=2))
for x in candidates:
 if x["cutoff"]==5:print(x["fin"],x["fout"],x["end_to_end_native"],x["gelu_total_same_integer_input"],x["signed_domain"],x["tail_rounding_identical_on_grid"])

