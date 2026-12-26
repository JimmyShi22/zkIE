#!/usr/bin/env python3
"""Independent integer Q51 floor to Q12 and GPT-2 LN2 reference."""
import argparse, hashlib, json, math
from fractions import Fraction
from pathlib import Path
import numpy as np
from safetensors import safe_open

p = argparse.ArgumentParser()
for name in ("residual", "snapshot", "capture", "out"):
    p.add_argument("--" + name, type=Path, required=True)
a = p.parse_args()
def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
def stats(values):
    x = np.abs(np.asarray(values, dtype=np.float64)).ravel()
    return dict(max=float(x.max()), mean=float(x.mean()), p99=float(np.quantile(x, .99)), p999=float(np.quantile(x, .999)))
w = a.snapshot / "model.safetensors"
c = a.snapshot / "config.json"
if digest(w) != "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707":
    raise ValueError("unexpected weights")
if digest(a.residual) != "f61def46690eb258c3da7c0ec64590d5309f977ee5f6201107746bc38672f0a6":
    raise ValueError("unexpected residual")
epsilon = Fraction(str(json.loads(c.read_text())["layer_norm_epsilon"]))
with safe_open(w, framework="np") as f:
    gamma = f.get_tensor("h.0.ln_2.weight").astype(np.float64)
    beta = f.get_tensor("h.0.ln_2.bias").astype(np.float64)
with np.load(a.capture) as z:
    xnative = z["layer0.ln2.input"][0, :60].astype(np.float64)
    ynative = z["layer0.ln2.output"][0, :60].astype(np.float64)
residual = np.fromfile(a.residual, dtype="<i8").reshape(64,768)
shift = 51 - 12
scale = 1 << shift
x = np.floor_divide(residual, scale).astype("<i8")
r = residual - x * scale
if np.any(r < 0) or np.any(r >= scale) or np.any(x < -(1 << 18)) or np.any(x >= (1 << 18)):
    raise ValueError("rescale range")
g = np.rint(gamma * 4096).astype("<i8")
b = np.rint(beta * 4096).astype("<i8")
E = 128849
T = 464943848
y = np.zeros((64,768), dtype="<i8")
aux = []
for i in range(60):
    row = [int(v) for v in x[i]]
    A, RA = divmod(sum(row), 768)
    v = [z - A for z in row]
    Q = sum(z*z for z in v) + E
    R = math.isqrt(Q)
    D = Q - R*R
    L = max(R+1, 64)
    B, U = divmod(T, L)
    if not B: raise ValueError("zero scale")
    for j in range(768):
        Z = (v[j]*B) // 4096
        y[i,j] = (Z*int(g[j])) // 4096 + int(b[j])
    aux.append([A,RA,Q,R,D,L,B,U])
a.out.mkdir(parents=True, exist_ok=True)
for name, val in (("input-q12", x), ("remainder", r), ("gamma-q12",g), ("beta-q12",b), ("output-q12",y)):
    val.tofile(a.out / (name + ".i64le"))
np.save(a.out / "aux.npy", np.asarray(aux,dtype=np.int64))
xq = x[:60].astype(np.float64)/4096
true_res = residual[:60].astype(np.float64)/(1 << 51)
normal = (xq - xq.mean(axis=1,keepdims=True)) / np.sqrt(((xq-xq.mean(axis=1,keepdims=True))**2).mean(axis=1,keepdims=True) + float(epsilon))
ref = normal * gamma + beta
out = y[:60].astype(np.float64)/4096
obj = {"source":{"weight_revision":a.snapshot.name,"weights_sha256":digest(w),"config_sha256":digest(c),"capture_sha256":digest(a.capture),"residual_sha256":digest(a.residual)}, "epsilon":str(epsilon), "shift":shift,"valid":60*768,"padded":4*768, "actual_input_integer_min":int(x.min()),"actual_input_integer_max":int(x.max()),"upstream_residual_vs_native":stats(true_res-xnative),"rescale_vs_residual":stats(xq-true_res),"ln2_integer_vs_same_input_real":stats(out-ref),"end_to_end_vs_native":stats(out-ynative),"gamma_q12_sha256":digest(a.out/"gamma-q12.i64le"),"beta_q12_sha256":digest(a.out/"beta-q12.i64le"),"output_q12_sha256":digest(a.out/"output-q12.i64le"),"status":"numeric reference only; no model proof"}
(a.out/"results.json").write_text(json.dumps(obj, indent=2)+"\n")
print(json.dumps(obj,indent=2))
