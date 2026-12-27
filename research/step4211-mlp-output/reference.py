"""Independent NumPy integer c_proj reference; no proving implementation imports."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from safetensors import safe_open
p=argparse.ArgumentParser()
p.add_argument("--weights",required=True);p.add_argument("--gelu",required=True)
p.add_argument("--capture",required=True);p.add_argument("--out",required=True)
a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
with safe_open(a.weights,framework="numpy") as f:
 w=f.get_tensor("h.0.mlp.c_proj.weight").astype(np.float64)
 b=f.get_tensor("h.0.mlp.c_proj.bias").astype(np.float64)
 fw=f.get_tensor("h.0.mlp.c_fc.weight").astype(np.float64)
 fb=f.get_tensor("h.0.mlp.c_fc.bias").astype(np.float64)
wi=np.rint(w*4096).astype(np.int64);bi=np.rint(b*4096).astype(np.int64)
fwi=np.rint(fw*4096).astype(np.int64);fbi=np.rint(fb*4096).astype(np.int64)
target=464943848;scale=4096;gamma=65536;beta=65536
z=(target+scale-1)//scale
ln_bound=(z*gamma+scale-1)//scale+beta
fc_bound=max(ln_bound*int(v)+abs(int(b))*4096 for v,b in zip(np.abs(fwi).sum(axis=0),fbi))
grid_bound=(fc_bound+4095)//4096
gelu_bound=grid_bound*4+6*16384
columns=[gelu_bound*int(v)+abs(int(b))*16384 for v,b in zip(np.abs(wi).sum(axis=0),bi)]
limit=(2**64-2**32)//2
assert max(columns)<limit
x=np.fromfile(a.gelu,dtype="<i8").reshape(64,3072)
assert np.max(np.abs(x))<=gelu_bound
# Certified global bound proves every partial sum fits int64 before NumPy matmul.
y=x@wi+bi*16384
y[60:]=0
native=np.load(a.capture)
fp=native["layer0.mlp.c_proj.output"].reshape(-1,768)[:60].astype(np.float64)
native_g=native["layer0.mlp.c_proj.input"].reshape(-1,3072)[:60].astype(np.float64)
g=x[:60].astype(np.float64)/16384
ref=g@w+b
quant=y[:60].astype(np.float64)/(2**26)
def stats(v):
 v=np.abs(v).ravel()
 return dict(max=float(v.max()),mean=float(v.mean()),p99=float(np.quantile(v,.99)),p999=float(np.quantile(v,.999)))
files={}
for name,v in [("weight-q12.i64le",wi),("bias-q12.i64le",bi),("output-q26.i64le",y)]:
 v.astype("<i8").tofile(out/name);files[name]=hashlib.sha256((out/name).read_bytes()).hexdigest()
r=dict(shapes=dict(weight=list(w.shape),output=list(y.shape)),ln_normalized_abs=z,ln_output_abs=ln_bound,
 fc_output_abs=fc_bound,gelu_abs=gelu_bound,weight_abs=int(np.abs(wi).max()),column_l1_max=int(np.abs(wi).sum(axis=0).max()),
 product_abs=gelu_bound*int(np.abs(wi).max()),accumulator_abs=max(gelu_bound*int(v) for v in np.abs(wi).sum(axis=0)),
 bias_aligned_abs=int(np.abs(bi).max())*16384,output_abs=max(columns),centered_limit=limit,margin=limit-max(columns),
 token_capacity={str(t):max(columns) for t in [16,64,512]},
 errors=dict(end_to_end=stats(quant-fp),upstream_propagated=stats((g-native_g)@w),
 projection_quantization=stats(quant-ref),weight_quantization=stats(g@(wi.astype(float)/4096-w)),
 bias_quantization=stats(bi.astype(float)/4096-b),fp32_arithmetic_reference=stats(native_g@w+b-fp)),
 sample_output_abs=int(np.abs(y).max()),files=files,
 provenance=dict(weights_sha256=hashlib.sha256(Path(a.weights).read_bytes()).hexdigest(),
 capture_sha256=hashlib.sha256(Path(a.capture).read_bytes()).hexdigest(),
 input_sha256=hashlib.sha256(Path(a.gelu).read_bytes()).hexdigest()))
(out/"numerics.json").write_text(json.dumps(r,indent=2)+"\n")
print(json.dumps(r,indent=2))
