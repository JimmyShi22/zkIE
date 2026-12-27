#!/usr/bin/env python3
"""Certified interval implications only; observed activations are not inputs."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
p.add_argument("--qkv-weights",type=Path,required=True)
p.add_argument("--qkv-bias",type=Path,required=True)
a=p.parse_args()
w=np.fromfile(a.qkv_weights,dtype="<i8").reshape(768,2304)
b=np.fromfile(a.qkv_bias,dtype="<i8")
assert b.shape==(2304,)
target=464943848; shift=12; weight_abs=65536; scale=1<<shift
# This is the existing generic normalized_affine_bound, using authenticated
# input/mean/scale/sqrt relations and authenticated static affine weights.
z=(target+scale-1)//scale
ln_abs=(z*weight_abs+scale-1)//scale+weight_abs
per_column=[ln_abs*sum(abs(int(x)) for x in w[:,j])+abs(int(b[j]))*scale for j in range(2304)]
rows=[]
for name,off in [("Q",0),("K",768),("V",1536)]:
 v=per_column[off:off+768]
 limit=(1<<28) if name!="V" else (1<<27)
 rows.append(dict(output=name,static_min_bound=min(v),static_max_bound=max(v),
                  required_abs_limit=limit,all_columns_imply_consumer=all(x<limit for x in v),
                  columns_not_implying=sum(x>=limit for x in v)))
center=((1<<64)-(1<<32))//2
mean=[]
for bits in (16,19):
 lo=-(1<<(bits-1));hi=-lo-1;n=768
 sum_bits=(abs(lo*n)-1).bit_length()+1
 assert lo*n>=-(1<<(sum_bits-1)) and hi*n<(1<<(sum_bits-1))
 assert (lo*n)//n==lo and (hi*n)//n==hi
 mean.append(dict(input_bits=bits,sum_bits=sum_bits,quotient_bits=bits,
                  sum_interval=[lo*n,hi*n],mean_interval=[lo,hi]))
root=[]
for bits in (40,48,60):
 s=(1<<(bits//2))-1
 assert s*s<(1<<bits)<=center
 root.append(dict(radicand_bits=bits,root_max=s,square_max=s*s,
                  derived_square_interval=[0,(1<<bits)-1]))
out=dict(buckets=[16,64,512],head_dimension=64,
 source_hashes={str(x.name):hashlib.sha256(x.read_bytes()).hexdigest() for x in (a.qkv_weights,a.qkv_bias)},
 ln_certified_abs_bound=ln_abs,qkv_linear=rows,mean=mean,square=root,
 conclusions=[
 "Existing normalized LN interval plus static weight L1 bounds does not generally imply Q/K/V consumer intervals; retain range proofs.",
 "Signed29 Q/K alone gives 2^62 dot bound, so retain explicit +/-2^60 Score constraints.",
 "Mean quotient follows the certified input interval; square follows root range and retained product relation.",
 "No observation-based range removal; no numerical output or precision change."
 ])
print(json.dumps(out,indent=2))
