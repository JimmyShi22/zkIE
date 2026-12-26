"""Offline comparison of saved LN1 integer semantics and exact reciprocal Q12."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
p.add_argument("--input",type=Path,required=True)
p.add_argument("--parameters",type=Path,required=True)
p.add_argument("--capture",type=Path,required=True)
p.add_argument("--out",type=Path,required=True)
a=p.parse_args()
raw=a.input.read_bytes();x=np.frombuffer(raw,dtype="<i8").reshape(64,768)
params=json.loads(a.parameters.read_text())
g=list(map(int,params["G"]));beta=list(map(int,params["beta"]))
native=np.load(a.capture)["layer0.ln1.output"][0,:60].astype(np.float64)
old=np.zeros((64,768),dtype="<i8");new=old.copy();old_scale=[];new_scale=[]
for row in range(60):
    values=list(map(int,x[row]));mean,ra=divmod(sum(values),768);v=[t-mean for t in values]
    s=sum(t*t for t in v)
    prev=464943848//max(math.isqrt(s+128849)+1,64)
    i=100000*(768*s-ra*ra)+768**2*(1<<24);j=100000*768**2*(1<<48)
    next_=math.isqrt(j//i)
    assert next_>0 and next_*next_*i<=j<(next_+1)**2*i
    old_scale.append(prev);new_scale.append(next_)
    for col,d in enumerate(v):
        old[row,col]=((d*prev)//4096*g[col])//4096+beta[col]
        new[row,col]=((d*next_)//4096*g[col])//4096+beta[col]
def stats(v):
    v=np.abs(v).ravel()
    return {"max":float(v.max()),"mean":float(v.mean()),"p99":float(np.quantile(v,.99)),"p999":float(np.quantile(v,.999))}
a.out.mkdir(parents=True,exist_ok=True)
(old_path:=a.out/"ln1-old.i64le").write_bytes(old.tobytes())
(new_path:=a.out/"ln1-reciprocal-q12.i64le").write_bytes(new.tobytes())
obj={"status":"offline comparison only; not a Model run or proof",
     "valid_rows":60,"changed_elements":int(np.count_nonzero(old[:60]!=new[:60])),
     "compared_elements":60*768,"old_scale_matches_saved_fixture":old_scale==list(map(int,params["B"][:60])),
     "old_mean_matches_saved_fixture":all(sum(map(int,x[i]))//768==int(params["A"][i]) for i in range(60)),
     "old_vs_reciprocal":stats((old[:60].astype(np.float64)-new[:60])/4096),
     "old_vs_fp32":stats(old[:60].astype(np.float64)/4096-native),
     "reciprocal_vs_fp32":stats(new[:60].astype(np.float64)/4096-native),
     "old_sha256":hashlib.sha256(old.tobytes()).hexdigest(),"new_sha256":hashlib.sha256(new.tobytes()).hexdigest(),
     "capture_sha256":hashlib.sha256(a.capture.read_bytes()).hexdigest(),
     "input_sha256":hashlib.sha256(raw).hexdigest(),
     "formula":"old integer sqrt+1 and target division vs exact true-mean epsilon reciprocal floor"}
(a.out/"comparison.json").write_text(json.dumps(obj,indent=2)+"\n");print(json.dumps(obj,indent=2))
