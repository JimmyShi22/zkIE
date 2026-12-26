import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
parser=argparse.ArgumentParser()
parser.add_argument("--residual", type=Path, required=True)
parser.add_argument("--fixture-dir", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--capture", type=Path, required=True)
args=parser.parse_args()
root=args.fixture_dir
args.out.mkdir(parents=True, exist_ok=True)
expected={args.capture: "d92acb6c0d6a53db8f963ddc676ec33ff3c84354f1d78f1f4e1b1fe8c3cc9ec5",args.residual: "f61def46690eb258c3da7c0ec64590d5309f977ee5f6201107746bc38672f0a6",root/"gamma-q12.i64le":"f21519943a943ef6099e72742505a94ab7f1004b8043cf11c2a006508e63e254",root/"beta-q12.i64le":"e22a2322e8963bf865dabf469a977ded2764f85d0fb72c79a0779920438bfc2a",root/"output-q12.i64le":"9213d4c5c12a51c80f81963b8f93a190a07500c7abaa9db67649a69027c7543d"}
for path,digest in expected.items():
 if hashlib.sha256(path.read_bytes()).hexdigest()!=digest: raise ValueError(f"unexpected fixture: {path.name}")
x=np.fromfile(args.residual,dtype="<i8").reshape(64,768)
g=np.fromfile(root/"gamma-q12.i64le",dtype="<i8")
b=np.fromfile(root/"beta-q12.i64le",dtype="<i8")
a=np.fromfile(root/"output-q12.i64le",dtype="<i8").reshape(64,768)
out=np.zeros((64,768),dtype="<i8"); ds=[]; maxdev=0.; widest=0
for i in range(60):
 row=list(map(int,x[i])); mean,ra=divmod(sum(row),768); v=[t-mean for t in row]
 num=sum(t*t for t in v)*100000+768*(1<<102); den=100000*768*(1<<24)
 d=math.isqrt(num//den); ds.append(d)
 if d<=0: raise ValueError("non-positive D")
 z=[t//d for t in v]
 for j,zi in enumerate(z): out[i,j]=(zi*int(g[j]))//4096+int(b[j])
 norm=sum(zi*zi for zi in z)/(1<<24)+768*1e-5*(1<<78)/(d*d)
 maxdev=max(maxdev,abs(norm-768)); widest=max(widest,max(abs(zi) for zi in z))
ref=(out[:60].astype(np.float64)-a[:60])/4096
vals=np.abs(ref).ravel(); st={"max":float(vals.max()),"mean":float(vals.mean()),"p99":float(np.quantile(vals,.99)),"p999":float(np.quantile(vals,.999))}
with np.load(args.capture) as capture:
 native=capture["layer0.ln2.output"][0,:60].astype(np.float64)
native_diff=np.abs(out[:60].astype(np.float64)/4096-native).ravel()
native_stats={"max":float(native_diff.max()),"mean":float(native_diff.mean()),"p99":float(np.quantile(native_diff,.99)),"p999":float(np.quantile(native_diff,.999))}
obj={"output_abs_difference_vs_native_fp32":native_stats, "status":"offline numeric only; no proof, no certified capacity or approximation bound", "D_method":"floor exact rational square root", "mean_and_Z_rounding":"Euclidean floor", "epsilon":"1/100000", "D_min":min(ds),"D_max":max(ds),"Z_max_abs":widest,"observed_normalization_max_deviation":maxdev,"output_abs_difference_vs_A":st,"integer_output_sha256":hashlib.sha256(out.astype("<i8").tobytes()).hexdigest()}
out.tofile(args.out/"fused-output-q12.i64le")
(args.out/"fused-numeric-results.json").write_text(json.dumps(obj,indent=2)+"\n")
print(json.dumps(obj,indent=2))
row=list(map(int,x[0])); mean=sum(row)//768; v=[t-mean for t in row]; d=ds[0]
variants=[]
for offset in (0,d//10000,-d//10000):
 d2=d+offset; z=[t//d2 for t in v]; norm=sum(zi*zi for zi in z)/(1<<24)+768*1e-5*(1<<78)/(d2*d2)
 variants.append((d2,z,norm))
print("illustrative row-0 alternatives, normalization with ideal real epsilon term, not proof:")
for d2,z,norm in variants:
 print(json.dumps({"D":d2,"normalization_delta":norm-768,"changed_Z":sum(a!=b for a,b in zip(z,variants[0][1])),"max_Z_delta":max(abs(a-b) for a,b in zip(z,variants[0][1]))}))
