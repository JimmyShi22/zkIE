#!/usr/bin/env python3
"""Independent exact integer c_fc and same-run native FP32 comparison."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from safetensors import safe_open
p=argparse.ArgumentParser()
for k in ("snapshot","capture","ln2","out"): p.add_argument("--"+k,type=Path,required=True)
a=p.parse_args()
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(x):
    x=np.abs(x).reshape(-1)
    return dict(count=x.size,max=float(x.max()),mean=float(x.mean()),p99=float(np.quantile(x,.99)),p999=float(np.quantile(x,.999)))
weights=a.snapshot/"model.safetensors"
assert sha(weights)=="248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
assert sha(a.capture)=="d92acb6c0d6a53db8f963ddc676ec33ff3c84354f1d78f1f4e1b1fe8c3cc9ec5"
assert sha(a.ln2)=="9213d4c5c12a51c80f81963b8f93a190a07500c7abaa9db67649a69027c7543d"
with safe_open(weights,framework="np") as f:
    w=f.get_tensor("h.0.mlp.c_fc.weight").astype(np.float64)
    b=f.get_tensor("h.0.mlp.c_fc.bias").astype(np.float64)
assert w.shape==(768,3072) and b.shape==(3072,)
with np.load(a.capture) as z:
    native_x=z["layer0.mlp.c_fc.input"][0,:60].astype(np.float64)
    native_y=z["layer0.mlp.c_fc.output"][0,:60].astype(np.float64)
x=np.fromfile(a.ln2,dtype="<i8").reshape(64,768)
wi=np.rint(w*4096).astype("<i8"); bi=np.rint(b*4096).astype("<i8")
# Same enforced upstream bound as config::output_limit(ln2_q12_config()).
span=(1<<19)-1; bmax=(1<<(464943848//64).bit_length())-1
zmax=(span*bmax+4095)//4096; gamma_limit=4096<<4
input_bound=(zmax*gamma_limit+4095)//4096+gamma_limit
colsum=np.abs(wi).sum(axis=0)
bounds=[input_bound*int(s)+abs(int(v))*4096 for s,v in zip(colsum,bi)]
center=((1<<64)-(1<<32))//2
assert max(bounds)<center and int(np.abs(x).max())<=input_bound
# Python arbitrary precision for every output: independent of Rust and int64 accumulation.
y=np.zeros((64,3072),dtype="<i8")
wo=wi.astype(object); bo=bi.astype(object)*4096
exact=x[:60].astype(object)@wo+bo
y[:60]=np.asarray(exact,dtype="<i8")
# Separate signed difference arrays, never subtract error summaries.
xr=x[:60].astype(np.float64)/4096; yr=y[:60].astype(np.float64)/(1<<24)
native_real=native_x@w+b
same_input_real=xr@w+b
weight_quant=xr@(wi.astype(np.float64)/4096)+b
a.out.mkdir(parents=True,exist_ok=True)
for name,v in (("weight-q12",wi),("bias-q12",bi),("output-q24",y)): v.tofile(a.out/(name+".i64le"))
obj=dict(source=dict(snapshot=a.snapshot.name,weights=sha(weights),capture=sha(a.capture),ln2=sha(a.ln2)),
    native_evidence="same-run captured layer0.mlp.c_fc input/output; first 60 causal tokens",
    valid_elements=60*3072,padding_elements=4*3072,
    precision=dict(input=12,weight=12,bias=12,output=24,bias_shift=12),
    capacity=dict(input_abs_bound=input_bound,max_weight_abs=int(np.abs(wi).max()),
        max_column_l1=int(colsum.max()),max_aligned_bias=int(np.abs(bi).max())*4096,
        product_abs_bound=input_bound*int(np.abs(wi).max()),max_partial_accumulator_bound=input_bound*int(colsum.max()),
        output_abs_bound=max(bounds),centered_field_limit=center,margin=center-max(bounds),
        token_buckets=[16,64,512],token_axis_not_reduced=True),
    end_to_end_vs_native=stats(yr-native_y),
    propagated_upstream=stats(same_input_real-native_real),
    operator_quantization=stats(yr-same_input_real),
    weight_quantization=stats(weight_quant-same_input_real),
    bias_quantization=stats(yr-weight_quant),
    native_kernel_vs_float64=stats(native_real-native_y),
    integer_mac_rounding_error=0,
    files={q.name:sha(q) for q in a.out.glob("*.i64le")})
(a.out/"results.json").write_text(json.dumps(obj,indent=2)+"\n")
print(json.dumps(obj,indent=2))
