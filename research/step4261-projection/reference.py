#!/usr/bin/env python3
"""Projection precision comparison on the same captured context and weights."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from safetensors import safe_open
p=argparse.ArgumentParser()
p.add_argument('--weights',type=Path,required=True)
p.add_argument('--capture',type=Path,required=True)
p.add_argument('--context',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
if sha(a.weights)!='248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707' or sha(a.capture)!='d92acb6c0d6a53db8f963ddc676ec33ff3c84354f1d78f1f4e1b1fe8c3cc9ec5': raise ValueError('fixture digest')
a.out.mkdir(parents=True,exist_ok=True)
with safe_open(a.weights,framework='np') as f:
    weight=f.get_tensor('h.0.attn.c_proj.weight').astype(np.float64)
    bias=f.get_tensor('h.0.attn.c_proj.bias').astype(np.float64)
with np.load(a.capture) as d:
    native_x=d['layer0.attn.c_proj.input'][0,:60].astype(np.float64)
    native_y=d['layer0.attn.c_proj.output'][0,:60].astype(np.float64)
x=np.fromfile(a.context,dtype='<i8').reshape(12,64,64).transpose(1,0,2).reshape(64,768)
bq=np.rint(bias*2**51).astype(np.int64)
xref=x[:60].astype(np.float64)/2**44
high=xref@weight+bias
def stats(v):
    v=np.abs(v).reshape(-1)
    return dict(max=float(v.max()),mean=float(v.mean()),p99=float(np.quantile(v,.99)),p999=float(np.quantile(v,.999)))
data={'source':{'weights':sha(a.weights),'capture':sha(a.capture),'context':sha(a.context)},'samples':60*768,'upstream_input':stats(xref-native_x),'upstream_at_projection':stats(high-native_y),'candidates':{}}
context_bound=(2**20+192)*2**27
center=(2**64-2**32)//2
for name,bits,shift in [('A',12,5),('B',7,0)]:
    wq=np.rint(weight*2**bits).astype(np.int64)
    xq=np.floor_divide(x,2**shift) if shift else x
    # Exact Python integer dot products, independent of machine integer overflow.
    y=np.empty((64,768),dtype=np.int64)
    for i in range(64):
        for k in range(768):
            value=sum(int(xq[i,j])*int(wq[j,k]) for j in range(768))+int(bq[k])
            if not -(2**63)<=value<2**63: raise OverflowError((i,k,value))
            y[i,k]=value
    y[60:]=0
    path=a.out/name;path.mkdir(exist_ok=True)
    for filename,arr in [('weight-q%d.i64le'%bits,wq),('bias-q51.i64le',bq),('output-q51.i64le',y)]:
        np.asarray(arr,dtype='<i8').tofile(path/filename)
    without_rescale=xref@(wq.astype(np.float64)/2**bits)+bias
    pred=y[:60].astype(np.float64)/2**51
    input_bound=(context_bound+(2**shift-1))//2**shift
    sums=np.abs(wq).sum(axis=0,dtype=np.int64)
    bounds=[input_bound*int(sums[k])+abs(int(bq[k])) for k in range(768)]
    result={'weight_fraction_bits':bits,'shift':shift,'input_bound':input_bound,'weight_column_l1_max':int(sums.max()),'matmul_bias_bound':max(bounds),'goldilocks_center':center,'residual_with_q51_abs_8':max(bounds)+2**54,'weight_quantization_on_same_context':stats(without_rescale-high),'rescale_only_same_quantized_weight':stats(pred-without_rescale),'new_total_vs_same_context_reference':stats(pred-high),'end_to_end_vs_native':stats(pred-native_y),'output_sha256':sha(path/'output-q51.i64le'),'weight_sha256':sha(path/('weight-q%d.i64le'%bits))}
    data['candidates'][name]=result
(a.out/'reference.json').write_text(json.dumps(data,indent=2)+'\n')
print(json.dumps(data,indent=2))
