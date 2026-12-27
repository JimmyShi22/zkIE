#!/usr/bin/env python3
"""Independent Python-integer GELU using the certified static table."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
for k in ("input","table","capture","out"):p.add_argument("--"+k,type=Path,required=True)
a=p.parse_args()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(a.input)=="cd7ea5c8d5cdefb1391b707f75ac9eb8e207b6a97533c52f0f9cad6de3ffe804"
assert sha(a.table)=="b4103a65303511abef7a00678881690f64c2cac83de566283bb818ca43b7472e"
x=np.fromfile(a.input,dtype="<i8").reshape(64,3072);table=np.fromfile(a.table,dtype="<i8")
y=np.zeros_like(x);s=4096;c=5*4096
for row in range(60):
 for col in range(3072):
  v=int(x[row,col]);q,r=divmod(v,s);q+=r>s//2 or (r==s//2 and q%2==1)
  u=max(q+c,0);tail=max(u-2*c,0);index=u-tail
  y[row,col]=int(table[index])+4*tail
a.out.mkdir(parents=True,exist_ok=True);f=a.out/"output-q14.i64le";y.tofile(f)
with np.load(a.capture) as z:native=z["layer0.mlp.act.output"][0,:60].astype(np.float64)
d=np.abs(y[:60]/16384.-native).reshape(-1)
out=dict(elements=int(y.size),valid_elements=60*3072,padding_zero=int((y[60:]==0).sum()),output_sha256=sha(f),
 input_sha256=sha(a.input),table_sha256=sha(a.table),fp32=dict(max=float(d.max()),mean=float(d.mean()),p99=float(np.quantile(d,.99)),p999=float(np.quantile(d,.999))))
(a.out/"reference.json").write_text(json.dumps(out,indent=2)+"\n");print(json.dumps(out,indent=2))

