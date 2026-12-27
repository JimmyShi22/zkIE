#!/usr/bin/env python3
"""Forward-only diagnostic using the separately interval-checked a4/b22 table."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import argparse, csv, hashlib, json, math, struct, subprocess, time
from pathlib import Path
import numpy as np

parser=argparse.ArgumentParser()
parser.add_argument("--capture",type=Path,required=True)
parser.add_argument("--binary",type=Path,required=True)
parser.add_argument("--case",required=True)
parser.add_argument("--output",type=Path,required=True)
args=parser.parse_args()
args.output.mkdir(parents=True,exist_ok=False)
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda:f.read(1048576),b""):h.update(part)
    return h.hexdigest()
manifest=json.loads((args.capture/"manifest.json").read_text())
case=next(c for c in manifest["cases"] if c["name"]==args.case and c["split"]=="validation")
path=args.capture/case["path"]
if sha(path)!=case["sha256"]:raise ValueError("capture hash")
n=case["length"]
a,b,h=4,22,22
cutoff=-256
raw=(Path(__file__).parent/"results/table-a4-b22.u64le").read_bytes()
if hashlib.sha256(raw).hexdigest()!="1570044862c57eb26127b30ec7097c2fe0d3c15469f3283c868acb823c05b07e":raise ValueError("table hash")
table=np.frombuffer(raw,dtype="<u8")
if table[-1]!=2**b:raise ValueError("table")
table_hash=hashlib.sha256(table.tobytes()).hexdigest()
def rne_array(numer,den):
    q,r=np.divmod(numer,den)
    return q+((r>den-r)|((r==den-r)&((q&1)!=0)))
records=[]
failures=[]
mismatch_count=0
with np.load(path) as data:
 for layer in range(2):
  X=data[f"layer{layer}.softmax.input"]
  P=data[f"layer{layer}.softmax.output"]
  V=data[f"layer{layer}.attn.c_attn.v"].reshape(1,n,12,64).transpose(0,2,1,3)
  for head in range(12):
   x=X[0,head].astype(np.float64)
   native=P[0,head].astype(np.float64)
   v=V[0,head].astype(np.float64)
   xq=np.rint(np.ldexp(x,27))
   valid=np.tril(np.ones((n,n),dtype=bool))
   if not np.isfinite(xq[valid]).all() or np.max(np.abs(xq[valid]))>=2**63:raise ValueError("X range")
   if not np.isfinite(native).all() or not np.isfinite(v).all() or np.any(native[~valid]!=0):raise ValueError("native P/V")
   xq=np.where(valid,xq,0).astype(np.int64)
   buf=bytearray(struct.pack("<QQQqQ",a,b,h,cutoff,len(table)))
   buf.extend(table.tobytes());buf.extend(struct.pack("<Q",n))
   for i in range(n):
    buf.extend(struct.pack("<Q",i+1));buf.extend(np.asarray(xq[i,:i+1],dtype="<i8").tobytes())
   start=time.monotonic()
   result=subprocess.run([str(args.binary)],input=buf,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True)
   elapsed=time.monotonic()-start
   got=np.frombuffer(result.stdout,dtype="<u8")
   if got.size!=n*(n+1)//2:raise ValueError("output size")
   cursor=0
   full=np.zeros((n,n),dtype=np.float64)
   for i in range(n):
    row=xq[i,:i+1];z=row-int(row.max())
    k=rne_array(z,2**(27-a))
    t=np.zeros(i+1,dtype=np.int64)
    inside=k>cutoff
    idx=k[inside]-cutoff-1
    if np.any(idx<0) or np.any(idx>=len(table)):raise ValueError("table index")
    t[inside]=table[idx].astype(np.int64)
    den=int(t.sum());want=rne_array(t*(2**h),den).astype(np.uint64)
    observed=got[cursor:cursor+i+1];cursor+=i+1
    bad=np.flatnonzero(observed!=want)
    mismatch_count+=len(bad)
    if len(bad):
     for j in bad:failures.append(dict(layer=layer,head=head,row=i,col=int(j),x=int(row[j]),k=int(k[j]),got=int(observed[j]),expected=int(want[j])))
    full[i,:i+1]=observed.astype(np.float64)/(2**h)
   error=np.abs(full-native)
   rowerr=error.sum(axis=1)
   attn=np.abs((full-native)@v)
   records.append(dict(case=args.case,length=n,layer=layer,head=head,count=int(valid.sum()),mismatches=mismatch_count,
      max_abs=float(error[valid].max()),mean_abs=float(error[valid].mean()),max_row_l1=float(rowerr.max()),
      max_row_sum_deviation=float(np.abs(full.sum(axis=1)-1).max()),max_attention_abs=float(attn.max()),
      zero_fraction=float(np.count_nonzero(full[valid]==0)/valid.sum()),adapter_seconds=elapsed))
   print(args.case,layer,head,"mismatches",mismatch_count,flush=True)
with (args.output/"heads.csv").open("w",newline="") as f:
 w=csv.DictWriter(f,fieldnames=records[0].keys(),lineterminator="
");w.writeheader();w.writerows(records)
(args.output/"failures.json").write_text(json.dumps(failures,indent=2)+"\n")
(args.output/"provenance.json").write_text(json.dumps(dict(capture_sha256=case["sha256"],
 manifest_sha256=sha(args.capture/"manifest.json"),binary_sha256=sha(args.binary),table_sha256=table_hash,
 a=a,b=b,h=h,cutoff=cutoff,table_count=len(table),table_generation="fixed table with independent outward-interval certificate",
 reference="independent numpy integer RNE, same interval-checked table",native="same-forward FP32 X, P, V",
 error_scope="standalone softmax replacement, not full integer model or proof",
 np_version=np.__version__),indent=2)+"\n")
if failures:raise SystemExit("integer reference mismatch")
