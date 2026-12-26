#!/usr/bin/env python3
"""Independent Q12 input + Q51 projection integer reference and FP32 comparison."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
for name in ('input','projection','capture','out'):
    p.add_argument('--'+name,type=Path,required=True)
p.add_argument("--input-bits",type=int,default=12)
p.add_argument("--output-bits",type=int,default=51)
a=p.parse_args()
if a.output_bits < a.input_bits: raise ValueError("input cannot be aligned exactly")
scale=1 << (a.output_bits-a.input_bits)
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()
if digest(a.capture)!='d92acb6c0d6a53db8f963ddc676ec33ff3c84354f1d78f1f4e1b1fe8c3cc9ec5':
    raise ValueError('native capture digest')
if digest(a.input)!='b9dc11db40a6273f6a6bbba0f3fed236e823f33828e84d4eff69eab82df84ef1':
    raise ValueError('integer input digest')
if digest(a.projection)!='3efacbfc97ef67bc76b90393466e9c55407a1c0fca2600c5d044c3fe983afaeb':
    raise ValueError('integer projection digest')
x=np.fromfile(a.input,dtype='<i8').reshape(-1,768)
projected=np.fromfile(a.projection,dtype='<i8').reshape(64,768)
with np.load(a.capture) as z:
    raw_x=z['layer0.ln1.input'][0,:60].astype(np.float64)
    native_projection=z['layer0.attn.c_proj.output'][0,:60].astype(np.float64)
    native_residual=z['layer0.ln2.input'][0,:60].astype(np.float64)
if not np.array_equal(x[:60],np.rint(raw_x*(1<<a.input_bits)).astype(np.int64)):
    raise ValueError('input quantization differs from native capture')
res=np.zeros((64,768),dtype='<i8')
for i in range(60):
    for j in range(768):
        v=int(x[i,j])*scale+int(projected[i,j])
        if not -(1<<63)<=v<(1<<63):raise OverflowError('integer residual')
        res[i,j]=v
a.out.mkdir(parents=True,exist_ok=True)
(res).tofile(a.out/'residual.i64le')
out=res[:60].astype(np.float64)/(1<<a.output_bits)
proj=projected[:60].astype(np.float64)/(1<<a.output_bits)
xquant=x[:60].astype(np.float64)/(1<<a.input_bits)
def stats(v):
    v=np.abs(v).ravel()
    return {'max':float(v.max()),'mean':float(v.mean()),'p99':float(np.quantile(v,.99)),
            'p999':float(np.quantile(v,.999)),'sum_abs':float(v.sum())}
obj={'source':{'input_sha256':digest(a.input),'projection_sha256':digest(a.projection),
               'capture_sha256':digest(a.capture)},
     'reference_sha256':digest(a.out/'residual.i64le'),
     'input_quantization_vs_native':stats(xquant-raw_x),
     'projection_upstream_vs_native':stats(proj-native_projection),
     'end_to_end_residual_vs_native':stats(out-native_residual),
     'fp32_native_addition_vs_float64_sum':stats(native_residual-(raw_x+native_projection)),
     'integer_residual_vs_exact_quantized_sum':stats(out-(proj+xquant)),
     'output_valid_elements':60*768,'output_padded_elements':4*768}
(a.out/'reference.json').write_text(json.dumps(obj,indent=2)+'\n')
print(json.dumps(obj,indent=2))
